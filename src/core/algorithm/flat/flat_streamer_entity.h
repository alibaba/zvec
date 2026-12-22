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
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>
#include <ailego/parallel/lock.h>
#include <ailego/utility/memory_helper.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/core/framework/index_context.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_streamer.h>
#include <zvec/turbo/batch_topk.h>
#include "flat_index_format.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

//! Reusable request-local buffers for storage-specific Flat search paths.
struct FlatSearchScratch {
  std::vector<const void *> vector_ptrs{};
  std::vector<const void *> extra_values{};
  std::vector<uint64_t> vector_keys{};
  std::vector<node_id_t> vector_positions{};
  std::vector<float> distances{};
  std::vector<uint8_t> query_buffer{};
  std::vector<uint8_t> key_presence{};
  turbo::BatchTopK batch_topk;
};

/*! Flat Streamer Entity
 */
class FlatStreamerEntity {
 public:
  typedef std::shared_ptr<FlatStreamerEntity> Pointer;

  //! Constructor
  explicit FlatStreamerEntity(IndexStreamer::Stats &stats);

  //! Destructor
  virtual ~FlatStreamerEntity() = default;

  //! Open the entity with storage
  int open(IndexStorage::Pointer storage, const IndexMeta &mt);

  //! Close the entity
  virtual int close();

  //! Flush Linear Meta information to storage
  int flush_linear_meta();

  //! Flush linear index to storage
  int flush(uint64_t checkpoint);

  //! Add vector to linear index
  virtual int add(uint64_t key, const void *vec, size_t size);

  //! Search in linear list with filter
  virtual int search(const void *query, const IndexFilter &filter,
                     uint32_t *scan_count, IndexDocumentHeap *heap,
                     IndexContext::Stats *context_stats,
                     FlatSearchScratch *scratch = nullptr,
                     size_t batch_size = 0, bool track_positions = false) const;

  //! Search the requested primary keys.
  virtual int search_by_p_keys(const void *query,
                               const std::vector<uint64_t> &p_keys,
                               const IndexFilter &filter,
                               IndexDocumentHeap *heap,
                               FlatSearchScratch *scratch = nullptr,
                               size_t batch_size = 0) const;

  // A storage-specific candidate-only operation. Generic layouts request
  // the streamer's existing full-result fallback without touching output.
  // Scores use the metric's internal representation and are optional.
  virtual int search_by_p_keys_fast(const void *query,
                                    const std::vector<uint64_t> &keys,
                                    int64_t *output_ids, float *output_scores,
                                    size_t topk,
                                    FlatSearchScratch *scratch) const;

  //! Search in a block
  int search_block(const void *query, const BlockLocation &bl,
                   const BlockHeader *hd, float norm_val,
                   IndexDocumentHeap *heap) const;

  //! Search in a block with filter
  int search_block(const void *query, const BlockLocation &bl,
                   const BlockHeader *hd, float norm_val,
                   const IndexFilter &filter, const DeletionMap *deletion_map,
                   IndexDocumentHeap *heap,
                   IndexContext::Stats *context_stats) const;

  //! Flat Search with filter
  int search_bf(const void *query, const IndexFilter &filter,
                IndexDocumentHeap *heap,
                IndexContext::Stats *context_stats) const;

  //! Retrieve the total vectors in the index
  size_t vector_count() const {
    return published_count_.load(std::memory_order_acquire);
  }

  size_t slot_count() const {
    return vector_count();
  }
  size_t live_count() const;
  uint32_t slot_position(uint32_t segment, uint32_t block, uint32_t slot) const;
  const void *get_vector_by_position(uint32_t id) const;
  int get_vector_by_position(uint32_t id,
                             IndexStorage::MemoryBlock &block) const;

  bool uses_buffer_pool() const {
    return storage_ && storage_->vec_buffer_pool();
  }

  // Retain the mmap backing for data read through existing iterators.
  int retain_stable_data(std::shared_ptr<const void> *lifetime) const;

  //! Retrieve the linear list count
  size_t linear_list_count() const {
    return meta_.header.linear_list_count;
  }

  //! Retrieve block size of the linear vector
  size_t linear_block_size() const {
    return meta_.header.block_size;
  }

  //! Retrieve the vectors count in one block
  size_t block_vector_count() const {
    // assert(meta_.header.block_vector_count == 32);
    return meta_.header.block_vector_count;
  }

  //! Retrieve IndexMeta of the linear index
  const IndexMeta &meta() const {
    return index_meta_;
  }

  //! Retrieve mutable IndexMeta of the linear index
  IndexMeta *mutable_meta() {
    return &index_meta_;
  }

  //! Retrieve vector by local id
  virtual const void *get_vector_by_key(uint64_t key) const;

  virtual int get_vector_by_key(const uint64_t key,
                                IndexStorage::MemoryBlock &block) const;

  int get_vectors_by_key(const uint64_t *keys, uint32_t count,
                         std::vector<IndexStorage::MemoryBlock> &blocks) const;

  //! Read vector by physical position, guarding against concurrent overwrites.
  int get_vector_for_live_position(uint32_t id, uint64_t expected_key,
                                   IndexStorage::MemoryBlock &block) const;

  //! Create a new iterator
  IndexProvider::Iterator::Pointer creater_iterator(
      bool include_empty = false) const;

  //! Create a new iterator, propagating allocation failures directly.
  IndexProvider::Iterator::Pointer create_iterator_or_throw() const;


  //! Set params
  void set_block_vector_count(uint32_t count) {
    meta_.header.block_vector_count = count;
  }

  void set_use_key_info_map(bool use_id_map) {
    use_key_info_map_ = use_id_map;
    LOG_DEBUG("use_key_info_map_: %d", (int)use_key_info_map_);
  }

  void set_use_external_vector(bool enabled) {
    use_external_vector_ = enabled;
    // Persist the physical layout independently of the logical vector meta.
    meta_.header.reserved_[0] = enabled ? 1 : 0;
  }

  // A null keys pointer denotes consecutive IDs starting at first_key.
  void key_presence(const uint32_t *keys, size_t count, uint32_t first_key,
                    std::vector<uint8_t> *present) const {
    present->resize(count);
    ailego::ReadLock lock(key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    for (size_t i = 0; i < count; ++i) {
      const auto key = keys ? keys[i] : first_key + i;
      (*present)[i] =
          key_info_map_ && key_info_map_->find(key) != key_info_map_->end();
    }
  }

  size_t registered_key_count() const {
    ailego::ReadLock lock(key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    return id_key_vector_.size();
  }

  size_t key_map_bucket_count() const {
    ailego::ReadLock lock(key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    return key_info_map_ ? key_info_map_->bucket_count() : 0;
  }

  bool has_scratch_key_map() const {
    return scratch_key_map_.has_value();
  }

  // Copy a bounded batch so source callbacks never run under the key lock.
  void get_registered_keys(size_t offset, size_t count,
                           std::vector<uint64_t> *keys) const {
    ailego::ReadLock lock(key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    offset = std::min(offset, id_key_vector_.size());
    count = std::min(count, id_key_vector_.size() - offset);
    auto begin = id_key_vector_.begin() + offset;
    keys->assign(begin, begin + count);
  }

  //! Set params
  void set_segment_size(uint32_t size) {
    meta_.segment_size = size;
  }

  //! Set params
  void set_linear_list_count(uint32_t count) {
    meta_.header.linear_list_count = count;
  }

  //! Set params
  void enable_filter_same_key(bool enabled) {
    if (enabled != filter_same_key_) {
      non_positional_key_counts_.clear();
      non_positional_keys_ready_ = false;
    }
    filter_same_key_ = enabled;
  }

  //! Set the turbo quantizer
  void set_quantizer(const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
    quantizer_ = quantizer;
  }

  //! Read a key without conflating a missing slot with a storage read error.
  //! A valid positional hole returns success with kInvalidKey.
  inline int get_key(uint32_t id, uint64_t *out) const {
    return out ? get_key_by_position(id, out) : IndexError_InvalidArgument;
  }

  //! Read keys from one physical block for a logical scan. Deleted rows,
  //! holes, and rows superseded by another binding yield kInvalidKey.
  int get_live_keys_in_block(uint64_t first, size_t count, uint64_t *keys,
                             const IndexFilter *filter = nullptr) const;

  //! Fetch the deletion map for a specific physical block.
  int get_block_deletion_map_value(uint32_t segment_id, uint32_t block_index,
                                   DeletionMap *deleted) const;

  //! Check whether (segment_id, block_index, slot) is the authoritative live
  //! binding for `key` (not superseded by a positional or later write).
  int is_authoritative_slot(uint32_t segment_id, uint32_t block_index,
                            uint32_t slot, uint64_t key, bool *live) const;

  inline void row_major_distance(const void *query, const void *feature,
                                 size_t fnum, float *out) const {
    const uint8_t *cur_feature = reinterpret_cast<const uint8_t *>(feature);
    if (quantizer_) {
      if (fnum > 1) {
        std::vector<const void *> dp_list(fnum);
        for (size_t f = 0; f < fnum; ++f) {
          dp_list[f] = cur_feature + f * index_meta_.element_size();
        }
        quantizer_->calc_distance_dp_query_batch(
            dp_list.data(), static_cast<int>(fnum), query, out);
      } else {
        *out = quantizer_->calc_distance_dp_query(cur_feature, query);
      }
      return;
    }
    for (size_t f = 0; f < fnum; ++f) {
      row_distance_(query, cur_feature, index_meta_.dimension(), out + f);
      cur_feature += index_meta_.element_size();
    }
  }

  virtual int add_vector_with_id(const uint32_t id, const void *query,
                                 const uint32_t element_size,
                                 bool require_new = false);

 protected:
  const IndexMetric::MatrixDistance &distance() const {
    return row_distance_;
  }

  const IndexMetric::MatrixBatchDistance &batch_distance() const {
    return batch_distance_;
  }

  const std::shared_ptr<zvec::turbo::Quantizer> &quantizer() const {
    return quantizer_;
  }

  size_t extra_values_size() const {
    return extra_values_size_;
  }

  const IndexMetric::DistanceBatchQueryPreprocessFunc &batch_query_preprocess()
      const {
    return batch_query_preprocess_;
  }

  int read_vector_by_position(uint32_t id,
                              IndexStorage::MemoryBlock &block) const;

  int get_key_by_position(uint32_t id, uint64_t *key) const;
  int get_deletion_map_by_position(uint32_t id, DeletionMap &deleted) const;

  void copy_key_positions(
      std::unordered_map<uint64_t, uint32_t> &positions) const;

  bool use_key_info_map() const {
    return use_key_info_map_;
  }

 public:
  //! Disable them
  FlatStreamerEntity(const FlatStreamerEntity &) = delete;
  FlatStreamerEntity &operator=(const FlatStreamerEntity &) = delete;

 private:
  template <size_t BATCH_SIZE>
  friend class FlatStreamerDumper;

  struct OverwriteState;

  struct BlockOverwriteInfo {
    uint32_t conflicted_slots{0};
    uint32_t key_changed_slots{0};
    uint64_t changed_old_key{kInvalidKey};
    uint64_t changed_new_key{kInvalidKey};
    uint8_t changed_count{0};

    bool slot_conflicted(uint32_t slot) const {
      return slot < 32 && (conflicted_slots & (uint32_t{1} << slot)) != 0;
    }
    bool slot_key_changed(uint32_t slot) const {
      return slot < 32 && (key_changed_slots & (uint32_t{1} << slot)) != 0;
    }
    bool slot_filtered_out(uint32_t slot, uint64_t observed_key,
                           const IndexFilter &filter) const {
      if (!filter.is_valid()) return false;
      if (!slot_key_changed(slot)) {
        return observed_key == kInvalidKey || filter(observed_key);
      }
      if (changed_count == 1) {
        const bool old_rejected =
            changed_old_key == kInvalidKey || filter(changed_old_key);
        const bool new_rejected =
            changed_new_key == kInvalidKey || filter(changed_new_key);
        return old_rejected && new_rejected;
      }
      return false;
    }
  };

  struct ActiveOverwriteRead {
    struct RowKey {
      uint32_t segment_id{0};
      uint32_t block_index{0};
      uint32_t slot{0};
    };

    const OverwriteState *state{nullptr};
    ActiveOverwriteRead *prev{nullptr};
    ActiveOverwriteRead *next{nullptr};
    RowKey single{};
    const RowKey *batch{nullptr};
    size_t batch_count{0};
    bool check_slot{true};
    bool is_key_batch{false};
    bool conflicted{false};
    uint32_t conflicted_slots{0};
    uint32_t key_changed_slots{0};
    uint64_t changed_old_key{kInvalidKey};
    uint64_t changed_new_key{kInvalidKey};
    uint8_t changed_count{0};

    ActiveOverwriteRead() = default;
    ActiveOverwriteRead(const ActiveOverwriteRead &) = delete;
    ActiveOverwriteRead &operator=(const ActiveOverwriteRead &) = delete;
    ~ActiveOverwriteRead() {
      unregister();
    }

    bool matches(uint32_t segment_id, uint32_t block_index,
                 uint32_t slot) const {
      if (batch) {
        for (size_t i = 0; i < batch_count; ++i) {
          if (batch[i].segment_id == segment_id &&
              batch[i].block_index == block_index && batch[i].slot == slot) {
            return true;
          }
        }
        return false;
      }
      return single.segment_id == segment_id &&
             single.block_index == block_index &&
             (!check_slot || single.slot == slot);
    }

    void mark_overwrite(uint32_t segment_id, uint32_t block_index,
                        uint32_t slot, uint64_t old_key, uint64_t new_key) {
      if (is_key_batch) {
        if (single.segment_id == segment_id &&
            single.block_index == block_index && slot >= single.slot &&
            slot - single.slot < 32) {
          const uint32_t bit = uint32_t{1} << (slot - single.slot);
          conflicted_slots |= bit;
          if (old_key != new_key) {
            key_changed_slots |= bit;
            if (changed_count == 0) {
              changed_old_key = old_key;
              changed_new_key = new_key;
              changed_count = 1;
            } else if (changed_old_key != old_key ||
                       changed_new_key != new_key) {
              changed_count = 2;
            }
          }
        }
        return;
      }
      if (matches(segment_id, block_index, slot)) {
        conflicted = true;
      }
    }

    void unregister();
    bool is_current() const;
    bool slot_is_current(uint32_t slot) const;
    bool slot_key_is_current(uint32_t slot) const;
    uint32_t clean_window_end(uint32_t start_slot, uint32_t max_end_slot) const;
  };

  struct OverwriteState {
    mutable std::mutex mutex{};
    bool active_overwrite{false};
    uint32_t active_segment_id{0};
    uint32_t active_block_index{0};
    uint32_t active_slot{0};
    uint64_t active_old_key{kInvalidKey};
    uint64_t active_new_key{kInvalidKey};
    mutable ActiveOverwriteRead *head{nullptr};
  };

  void decode_location(const VectorLocation &location, uint32_t *block_index,
                       uint32_t *slot) const;
  bool begin_row_overwrite_read(const VectorLocation &location,
                                ActiveOverwriteRead *guard) const;
  bool begin_batch_overwrite_read(const ActiveOverwriteRead::RowKey *rows,
                                  size_t count,
                                  ActiveOverwriteRead *guard) const;
  bool begin_block_overwrite_read(uint32_t segment_id, uint32_t block_index,
                                  ActiveOverwriteRead *guard) const;
  bool begin_key_batch_overwrite_read(uint32_t segment_id, uint32_t block_index,
                                      uint32_t batch_first,
                                      uint32_t current_slot,
                                      ActiveOverwriteRead *guard) const;
  void begin_block_slots_read(uint32_t segment_id, uint32_t block_index,
                              ActiveOverwriteRead *guard) const;
  void end_block_slots_read(ActiveOverwriteRead *guard,
                            BlockOverwriteInfo *info) const;
  bool end_overwrite_read(ActiveOverwriteRead *guard) const;

  int read_block_payload(const BlockLocation &block,
                         IndexStorage::MemoryBlock &vectors,
                         IndexStorage::MemoryBlock &keys,
                         BlockOverwriteInfo *overwrite_info = nullptr) const;

  struct ScanSnapshot {
    size_t published;
    BlockLocation head{};
    uint32_t last_slot{0};

    uint16_t visible_rows(const BlockLocation &block, uint16_t rows) const {
      if (block.segment_id == head.segment_id &&
          block.block_index == head.block_index && rows > last_slot) {
        return static_cast<uint16_t>(last_slot + 1);
      }
      return rows;
    }
  };

  int search_batch_rows(const void *query, const IndexFilter &filter,
                        uint32_t *scan_count, IndexDocumentHeap *heap,
                        IndexContext::Stats *context_stats,
                        FlatSearchScratch *scratch, size_t batch_size,
                        const ScanSnapshot &snapshot,
                        bool track_positions) const;

  /*! Iterator of all the linear list
   */
  class Iterator : public IndexProvider::Iterator {
   public:
    //! Constructor
    explicit Iterator(const FlatStreamerEntity::Pointer &entity);
    explicit Iterator(int status) noexcept
        : entity_(nullptr),
          buffered_(false),
          element_size_(0),
          remaining_(0),
          status_(status) {}
    //! Retrieve pointer of data
    const void *data() const override {
      if (!is_valid()) return nullptr;
      if (buffered_) {
        if (data_) return data_;
        if (block_vector_index_ < window_end_ &&
            (key_observed_ || keys_are_current())) {
          data_ = static_cast<const char *>(row_.data()) +
                  (block_vector_index_ - window_start_) * element_size_;
          return data_;
        }
        return read_vector();
      }
      return reinterpret_cast<const char *>(data_) +
             block_vector_index_ * element_size_;
    }
    //! Test if the iterator is valid
    bool is_valid() const override {
      return remaining_ != 0 && status_ == 0;
    }
    int status() const override {
      return status_;
    }
    //! Retrieve primary key
    uint64_t key() const override {
      if (!is_valid()) return kInvalidKey;
      if (!buffered_) return keys_[block_vector_index_];
      if (entity_->overwrite_state_) {
        if (!key_observed_ && !data_ && !key_slot_is_current()) {
          read_key_batch();
          if (status_ != 0) return kInvalidKey;
        }
        key_observed_ = true;
      }
      return buffered_key();
    }
    //! Next iterator
    void next() override {
      if (!is_valid()) return;
      if (--remaining_ == 0) {
        key_read_.unregister();
        block_.reset();
        row_ = {};
        return;
      }
      if (buffered_) {
        consecutive_payload_ = data_ != nullptr;
        data_ = nullptr;
        key_observed_ = false;
      }
      if (++block_vector_index_ == block_vector_count_) {
        ++block_index_;
        this->read_next_block();
      } else if (buffered_ && block_vector_index_ % kKeyBatch == 0) {
        read_key_batch();
      }
    }

    uint32_t segment_id() const {
      return segment_id_;
    }
    uint32_t block_index() const {
      return block_index_;
    }
    bool observed_key_changed() const {
      return buffered_ && key_observed_ && !key_slot_is_current();
    }
    uint32_t slot() const {
      return block_vector_index_;
    }

   private:
    //! Read next non-empty block
    void read_next_block();
    void read_key_batch() const;
    void fetch_key_batch() const;
    const void *read_vector() const;
    bool try_read_payload_window(const IndexStorage::Segment &segment,
                                 size_t offset, size_t bytes) const;

    bool keys_are_current() const {
      return !entity_->overwrite_state_ ||
             key_read_.slot_is_current(block_vector_index_);
    }

    bool key_slot_is_current() const {
      return !entity_->overwrite_state_ ||
             key_read_.slot_key_is_current(block_vector_index_);
    }

    uint64_t buffered_key() const {
      return key_batch_[block_vector_index_ % kKeyBatch];
    }

    //! Members
    static constexpr size_t kKeyBatch = 32;
    const FlatStreamerEntity::Pointer entity_;
    const bool buffered_;
    const size_t element_size_;
    IndexStorage::MemoryBlock block_;
    mutable ailego::BudgetedAlignedBuffer row_;
    mutable const void *data_{nullptr};
    mutable uint32_t window_start_{0};
    mutable uint32_t window_end_{0};
    bool consecutive_payload_{false};
    mutable bool can_batch_payload_{true};
    mutable bool key_observed_{false};
    mutable ActiveOverwriteRead key_read_{};
    mutable std::array<uint64_t, kKeyBatch> key_batch_;
    const uint64_t *keys_{nullptr};
    uint32_t segment_id_{1u};  // The first segment is header info
    uint32_t block_index_{0u};
    uint32_t block_vector_index_{0u};
    uint32_t block_vector_count_{0u};
    size_t remaining_{0};
    mutable int status_{0};
  };

  //! Retrive storage segment by index
  IndexStorage::Segment::Pointer get_segment(size_t index) const {
    // Copy the shared_ptr before unlocking: append may reallocate the cache.
    // Readers can also mutate the cache through the lazy fill below.
    std::lock_guard<std::mutex> lock(segments_mutex_);
    for (size_t i = segments_.size(); i <= index; ++i) {
      auto segment_id =
          ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, i);
      auto segment = storage_->get(segment_id);
      if (!segment) {
        LOG_ERROR("Failed to get segment %s", segment_id.c_str());
        return IndexStorage::Segment::Pointer();
      }
      segments_.emplace_back(std::move(segment));
    }
    return segments_[index];
  }

  //! Rejust the segment size as to aligned by page size
  void adjust_segment_size(StreamerLinearMeta *mt) {
    if (mt->segment_size < mt->header.block_size) {
      mt->segment_size = mt->header.block_size;
    }
    mt->segment_size = ailego_align(
        mt->segment_size / mt->header.block_size * mt->header.block_size,
        ailego::MemoryHelper::PageSize());
  }

  //! Init with an empty storage
  int init_storage(IndexStorage::Pointer storage);

  //! Load linear meta information from storage
  int load_linear_meta(IndexStorage::Pointer storage);

  //! Create a typed iterator for internal consumers (e.g. FlatStreamerDumper).
  std::unique_ptr<Iterator> create_flat_iterator_or_throw() const;

  //! Load keys to keys map
  int load_segment_keys_to_map(BlockLocation block);
  int ensure_non_positional_keys_loaded();
  int rebuild_live_count();
  int count_live_key(uint64_t key, size_t *count) const;
  IndexProvider::Iterator::Pointer create_logical_iterator_or_throw(
      bool include_empty) const;
  int check_live_key_and_prepare(uint64_t key, bool prepare_non_positional,
                                 bool *found, size_t *prepared_slot);
  bool should_replace_key_binding(uint64_t key, const VectorLocation &existing,
                                  const VectorLocation &candidate) const;
  int is_superseded_non_positional_row(uint64_t pos, uint64_t key,
                                       bool *superseded) const;

  bool locate_position(uint64_t id, VectorLocation *location,
                       size_t *key_offset = nullptr,
                       uint32_t *block_index = nullptr,
                       uint32_t *slot = nullptr) const;
  int resolve_key_locked(uint64_t key, VectorLocation *location) const;
  uint64_t position_for_location(const VectorLocation &location) const;
  bool block_first_position(const BlockLocation &block, uint64_t *pos) const;

  //! Load index from storage
  int load_storage(IndexStorage::Pointer storage);

  //! Check whether the block is empty
  bool is_valid_block(const BlockLocation &block) const {
    return block.segment_id != 0;
  }

  //! Update header block of an linear list
  int update_head_block(const BlockLocation &block) {
    auto hd_segment = get_segment(0);
    if (!hd_segment) {
      return IndexError_WriteData;
    }
    const IndexStorage::SegmentData write{0, sizeof(block), &block};
    if (!hd_segment->write_batch(&write, 1)) {
      LOG_ERROR("Failed to write head block location");
      return hd_segment->write_error();
    }

    return 0;
  }

  //! Alloc a new segment
  int alloc_segment();

  //! Recompute segment_first_id_ entries strictly after from_segment.
  void sync_segment_first_ids(size_t from_segment);

  //! Locate the first segment at or after *cursor_segment_id with space for a
  //! block, allocating a new segment only after all existing trailing segments
  //! are full.
  int find_or_alloc_block_segment(size_t *cursor_segment_id,
                                  IndexStorage::Segment::Pointer *out_segment,
                                  size_t *out_segment_id);

  //! Alloc a new block
  int alloc_block(const BlockLocation &next, BlockLocation *block);

  //! Write zero payloads and kInvalidKey markers for unpublished hole slots.
  int write_unpublished_holes(IndexStorage::Segment &segment,
                              uint32_t block_index, uint32_t first_slot,
                              uint32_t hole_count, size_t vec_size) const;

  //! Write a target row and its block header using BufferPool streaming rules.
  int write_target_and_header(IndexStorage::Segment &segment,
                              uint32_t block_index, uint32_t slot, uint64_t key,
                              const void *data, size_t size,
                              const BlockHeader &header) const;

  //! Add a record to a block
  int add_to_block(const BlockLocation &block, uint64_t key, const void *data,
                   size_t size);

  using KeyMapAllocator = ailego::ConditionalBudgetedAllocator<
      std::pair<const uint64_t, VectorLocation>>;
  using KeyMap =
      std::unordered_map<uint64_t, VectorLocation, std::hash<uint64_t>,
                         std::equal_to<uint64_t>, KeyMapAllocator>;
  class NonPositionalKeyTable {
   public:
    struct Entry {
      uint64_t key{kInvalidKey};
      uint64_t count{0};
    };
    static constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();

    explicit NonPositionalKeyTable(bool budgeted = false) noexcept
        : entries_(ailego::ConditionalBudgetedAllocator<Entry>(budgeted)),
          budgeted_(budgeted) {}

    void set_budgeted(bool budgeted) noexcept {
      budgeted_ = budgeted;
      clear();
    }

    bool empty() const noexcept {
      return size_ == 0;
    }

    void clear() noexcept {
      ailego::ConditionalBudgetedVector<Entry>(
          ailego::ConditionalBudgetedAllocator<Entry>(budgeted_))
          .swap(entries_);
      size_ = 0;
      used_ = 0;
    }

    bool contains(uint64_t key) const noexcept {
      if (size_ == 0 || key == kInvalidKey) return false;
      const size_t mask = entries_.size() - 1;
      size_t idx = hash_key(key) & mask;
      while (true) {
        const Entry &e = entries_[idx];
        if (e.count == 0) return false;
        if (e.key == key) return true;
        idx = (idx + 1) & mask;
      }
    }

    void find_or_prepare_insert(uint64_t key, bool prepare_slot, bool *found,
                                size_t *slot_out) {
      *found = false;
      *slot_out = kNoSlot;
      if (key == kInvalidKey) return;
      size_t first_free = kNoSlot;
      if (!entries_.empty()) {
        const size_t mask = entries_.size() - 1;
        size_t idx = hash_key(key) & mask;
        while (true) {
          const Entry &e = entries_[idx];
          if (e.count == 0) {
            if (first_free == kNoSlot) first_free = idx;
            break;
          }
          if (e.key == key) {
            *found = true;
            return;
          }
          if (e.key == kInvalidKey && first_free == kNoSlot) {
            first_free = idx;
          }
          idx = (idx + 1) & mask;
        }
      }
      if (!prepare_slot) return;
      const bool needs_new_used =
          entries_.empty() || entries_[first_free].count == 0;
      if (entries_.empty() ||
          (needs_new_used && (used_ + 1) * 10 > entries_.size() * 7)) {
        const size_t next_cap = entries_.empty()
                                    ? size_t{16}
                                    : ((size_ + 1) * 10 <= entries_.size() * 4
                                           ? entries_.size()
                                           : entries_.size() * 2);
        rehash(next_cap);
        first_free = find_insert_slot(key);
      }
      *slot_out = first_free;
    }

    void commit_prepared(size_t slot, uint64_t key) noexcept {
      ailego_assert(slot < entries_.size());
      Entry &e = entries_[slot];
      if (e.count == 0) {
        ++used_;
      }
      e.key = key;
      e.count = 1;
      ++size_;
    }

    void increment(uint64_t key) {
      if (key == kInvalidKey) return;
      size_t slot = kNoSlot;
      if (!entries_.empty()) {
        const size_t mask = entries_.size() - 1;
        size_t idx = hash_key(key) & mask;
        while (true) {
          Entry &e = entries_[idx];
          if (e.count == 0) {
            slot = idx;
            break;
          }
          if (e.key == key) {
            ++e.count;
            return;
          }
          idx = (idx + 1) & mask;
        }
      }
      if (entries_.empty() || (used_ + 1) * 10 > entries_.size() * 7) {
        rehash(entries_.empty() ? size_t{16} : entries_.size() * 2);
        slot = find_insert_slot(key);
      }
      if (entries_[slot].count == 0) {
        ++used_;
      }
      entries_[slot] = Entry{key, 1};
      ++size_;
    }

    void decrement(uint64_t key) noexcept {
      if (size_ == 0 || key == kInvalidKey) return;
      const size_t mask = entries_.size() - 1;
      size_t idx = hash_key(key) & mask;
      while (true) {
        Entry &e = entries_[idx];
        if (e.count == 0) return;
        if (e.key == key) {
          if (e.count > 1) {
            --e.count;
          } else {
            e.key = kInvalidKey;
            e.count = 1;  // tombstone
            --size_;
          }
          return;
        }
        idx = (idx + 1) & mask;
      }
    }

   private:
    static uint64_t hash_key(uint64_t x) noexcept {
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      x ^= x >> 31;
      return x;
    }

    size_t find_insert_slot(uint64_t key) const noexcept {
      const size_t mask = entries_.size() - 1;
      size_t idx = hash_key(key) & mask;
      while (entries_[idx].count != 0 && entries_[idx].key != kInvalidKey) {
        idx = (idx + 1) & mask;
      }
      return idx;
    }

    void rehash(size_t next_cap) {
      ailego::ConditionalBudgetedVector<Entry> next(
          next_cap, Entry{},
          ailego::ConditionalBudgetedAllocator<Entry>(budgeted_));
      const size_t mask = next_cap - 1;
      for (const Entry &e : entries_) {
        if (e.count != 0 && e.key != kInvalidKey) {
          size_t idx = hash_key(e.key) & mask;
          while (next[idx].count != 0) {
            idx = (idx + 1) & mask;
          }
          next[idx] = e;
        }
      }
      entries_.swap(next);
      used_ = size_;
    }

    ailego::ConditionalBudgetedVector<Entry> entries_{};
    size_t size_{0};
    size_t used_{0};
    bool budgeted_{false};
  };
  std::unique_ptr<KeyMap> make_key_map() const {
    return std::make_unique<KeyMap>(0, std::hash<uint64_t>{},
                                    std::equal_to<uint64_t>{},
                                    KeyMapAllocator(use_pool_budget_));
  }
  KeyMap::node_type prepare_key(uint64_t key);
  void publish_key_locked(uint64_t key, const VectorLocation &location,
                          KeyMap::node_type &pending);

 private:
  size_t stored_vector_size() const {
    return use_external_vector_ ? 0 : index_meta_.element_size();
  }

  size_t get_block_offset(uint32_t block_index) const {
    return block_index * linear_block_size();
  }

  size_t get_block_header_offset(uint32_t block_index) const {
    return get_block_offset(block_index) + linear_block_size() -
           sizeof(BlockHeader);
  }

  size_t get_block_deletion_map_offset(uint32_t block_index) const {
    return get_block_header_offset(block_index) - sizeof(DeletionMap);
  }

  size_t get_block_key_offset(uint32_t block_index,
                              uint32_t vector_index) const {
    return get_block_offset(block_index) +
           block_vector_count() * stored_vector_size() +
           sizeof(uint64_t) * vector_index;
  }

  size_t get_block_vector_offset(uint32_t block_index,
                                 uint32_t vector_index) const {
    return this->get_block_offset(block_index) +
           vector_index * stored_vector_size();
  }

 private:
  //! Constants
  static constexpr size_t kMaxSegmentId = std::numeric_limits<uint32_t>::max();
  static constexpr size_t kMaxBlockId = std::numeric_limits<uint32_t>::max();

  //! Members
  mutable std::mutex mutex_{};
  // Protects the segment cache, independently of the serialized add path.
  // Open/close and initial loading require external lifecycle exclusion.
  mutable std::mutex segments_mutex_{};
  // Distance loops repeatedly read this metadata. Keep it off the cache line
  // written by segment-cache locking in concurrent queries.
  alignas(AILEGO_CACHE_LINE_SIZE) IndexMeta index_meta_{};
  bool use_external_vector_{false};
  IndexStorage::Pointer storage_{};
  std::shared_ptr<OverwriteState> overwrite_state_;
  // Distance callbacks may capture the metric's state (for example MIPS).
  IndexMetric::Pointer metric_{};
  IndexMetric::MatrixDistance row_distance_{}, column_distance_{};
  IndexMetric::MatrixBatchDistance batch_distance_{};
  std::shared_ptr<zvec::turbo::Quantizer> quantizer_{};
  IndexMetric::DistanceBatchQueryPreprocessFunc batch_query_preprocess_{};
  size_t extra_values_size_{0};
  mutable ailego::ConditionalBudgetedVector<IndexStorage::Segment::Pointer>
      segments_{
          ailego::ConditionalBudgetedAllocator<IndexStorage::Segment::Pointer>(
              false)};
  ailego::ConditionalBudgetedVector<uint64_t> segment_first_id_{
      ailego::ConditionalBudgetedAllocator<uint64_t>(false)};
  IndexStreamer::Stats &stats_;
  mutable ailego::SharedMutex key_info_map_lock_{};
  std::unique_ptr<KeyMap> key_info_map_{};
  // Writer-only scratch map (serialized by mutex_) initialized only on writable
  // ID-map entities so read-only / iterator entities never allocate buckets and
  // reopened writable entities already have buckets reserved before first add.
  std::optional<KeyMap> scratch_key_map_{};
  // Writer-only non-positional key count table (serialized by mutex_) used
  // when ID map is disabled so positional writes / read-only reopens allocate
  // zero map memory while primary-key appends stay single-probe O(1).
  NonPositionalKeyTable non_positional_key_counts_{};
  bool non_positional_keys_ready_{false};
  ailego::ConditionalBudgetedVector<uint64_t> id_key_vector_{
      ailego::ConditionalBudgetedAllocator<uint64_t>(false)};
  std::atomic<size_t> published_count_{0};
  // Positional mode has no key map. Track visible rows without scanning on
  // count(), and retain the slow path for legacy non-positional aliases.
  std::atomic<size_t> live_vector_count_{0};
  bool has_non_positional_rows_{false};  // serialized by mutex_ after open
  // Logical iterators refer to the owner's directory until close.
  std::shared_ptr<const uint8_t> iterator_lifetime_{};
  bool filter_same_key_{false};
  // Linear metadata only needs rewriting after creation or vector writes.
  bool meta_dirty_{false};
  bool use_key_info_map_{true};
  bool use_pool_budget_{false};
  StreamerLinearMeta meta_{};
};

/*! A Flat entity backed by aligned row-major contiguous memory. */
class FlatContiguousStreamerEntity : public FlatStreamerEntity {
 public:
  explicit FlatContiguousStreamerEntity(IndexStreamer::Stats &stats)
      : FlatStreamerEntity(stats) {}
  ~FlatContiguousStreamerEntity() override = default;

  int build_contiguous_memory();
  int close() override;

  int add(uint64_t key, const void *vec, size_t size) override;
  int add_vector_with_id(uint32_t id, const void *query, uint32_t element_size,
                         bool require_new = false) override;

  int search(const void *query, const IndexFilter &filter, uint32_t *scan_count,
             IndexDocumentHeap *heap, IndexContext::Stats *context_stats,
             FlatSearchScratch *scratch, size_t batch_size,
             bool track_positions = false) const override;
  int search_by_p_keys(const void *query, const std::vector<uint64_t> &p_keys,
                       const IndexFilter &filter, IndexDocumentHeap *heap,
                       FlatSearchScratch *scratch,
                       size_t batch_size) const override;

  int search_by_p_keys_fast(const void *query,
                            const std::vector<uint64_t> &keys,
                            int64_t *output_ids, float *output_scores,
                            size_t topk,
                            FlatSearchScratch *scratch) const override;

  bool is_contiguous() const {
    return !!load_contiguous_storage();
  }

 private:
  struct ContiguousDeleter {
    size_t size;
    void operator()(char *ptr) const {
      ailego::MemoryHelper::FreeHugePage(ptr, size);
    }
  };

  struct ContiguousStorage {
    std::shared_ptr<char> vector_memory{};
    size_t vector_stride{0};
    size_t vector_count{0};
    size_t deleted_count{0};
    std::vector<bool> deleted_rows{};
    std::unordered_map<uint64_t, uint32_t> key_to_position{};
    std::vector<uint64_t> position_to_key{};

    bool is_deleted(size_t position) const {
      return position < deleted_rows.size() && deleted_rows[position];
    }
  };

  // Same lifetime model as HNSW/Vamana contiguous entity clones: a search
  // keeps shared ownership of one immutable generation while add() removes
  // the entity's owner reference and falls back to mmap storage.
  std::shared_ptr<const ContiguousStorage> load_contiguous_storage() const {
    return std::atomic_load_explicit(&contiguous_storage_,
                                     std::memory_order_acquire);
  }

  void degrade_to_mmap();
  int evaluate_distances(const ContiguousStorage &storage, const void *query,
                         const std::vector<uint64_t> *p_keys,
                         const IndexFilter &filter, size_t batch_size,
                         FlatSearchScratch *scratch,
                         IndexContext::Stats *context_stats,
                         IndexDocumentHeap *heap) const;
  const void *get_vector_ptr(const ContiguousStorage &storage,
                             size_t position) const;
  const void *get_vector_ptr_by_key(const ContiguousStorage &storage,
                                    uint64_t key) const;

  // Padding is only for the rebuilt in-memory copy, not the index format.
  static constexpr size_t kVectorAlignment = AILEGO_CACHE_LINE_SIZE;
  std::shared_ptr<const ContiguousStorage> contiguous_storage_{};
};

}  // namespace core
}  // namespace zvec
