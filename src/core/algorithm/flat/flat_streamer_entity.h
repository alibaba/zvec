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
#include <unordered_map>
#include <vector>
#include <ailego/parallel/lock.h>
#include <ailego/utility/memory_helper.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/buffer/retained_block_allocator.h>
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
  ailego::BudgetedVector<const void *> vector_ptrs{};
  ailego::BudgetedVector<const void *> extra_values{};
  ailego::BudgetedVector<uint64_t> vector_keys{};
  ailego::BudgetedVector<float> distances{};
  ailego::BudgetedVector<uint8_t> query_buffer{};
  ailego::BudgetedVector<uint8_t> key_presence{};
  turbo::BatchTopK batch_topk;
};

/*! Flat Streamer Entity
 */
class FlatStreamerEntity {
 public:
  typedef std::shared_ptr<FlatStreamerEntity> Pointer;

  struct ProviderDirectory {
    ailego::MemoryReservation metadata;
    IndexStorage::Pointer storage;
    ailego::BudgetedVector<IndexStorage::Segment::Pointer> segments;
    ailego::BudgetedVector<uint64_t> first_ids;
    uint64_t generation{0}, count{0};
    size_t block_bytes{0}, row_bytes{0}, rows_per_block{0};
  };
  // Shared aligned snapshot storage for provider batches and direct reads.
  // Failure requests exact-size row allocations from the caller.
  static IndexStorage::MemoryBlock acquire_provider_arena(
      class ReusableReadScratch &scratch, size_t bytes, size_t count,
      size_t *stride);

  std::unique_ptr<ProviderDirectory> prepare_provider_directory(
      uint64_t count) const;
  int get_directory_vectors(const uint64_t *keys, uint32_t count,
                            std::vector<IndexStorage::MemoryBlock> &blocks,
                            const ProviderDirectory &directory,
                            class ReusableReadScratch *scratch) const;
  int get_directory_vectors(const uint64_t *keys, uint32_t count,
                            IndexProvider::VectorBlocks &blocks,
                            const ProviderDirectory &directory,
                            class ReusableReadScratch *scratch) const;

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
                     uint32_t *scan_count, IndexCandidateHeap *heap,
                     IndexContext::Stats *context_stats,
                     FlatSearchScratch *scratch = nullptr,
                     size_t batch_size = 0) const;

  //! Search the requested primary keys.
  virtual int search_by_p_keys(const void *query,
                               const std::vector<uint64_t> &p_keys,
                               const IndexFilter &filter,
                               IndexCandidateHeap *heap,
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
                   IndexCandidateHeap *heap, float *distances) const;

  //! Search in a block with filter
  int search_block(const void *query, const BlockLocation &bl,
                   const BlockHeader *hd, float norm_val,
                   const IndexFilter &filter, const DeletionMap *deletion_map,
                   IndexCandidateHeap *heap, IndexContext::Stats *context_stats,
                   float *distances) const;

  //! Flat Search with filter
  int search_bf(const void *query, const IndexFilter &filter,
                IndexCandidateHeap *heap,
                IndexContext::Stats *context_stats) const;

  //! Clone the entity
  virtual FlatStreamerEntity::Pointer clone() const;

  //! Retrieve the total vectors in the index
  size_t vector_count() const {
    return published_count_.load(std::memory_order_acquire);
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

  int get_vectors_by_key(const uint64_t *keys, uint32_t count,
                         IndexProvider::VectorBlocks &blocks) const;

  bool supports_direct_snapshots() const {
    return storage_ && (storage_->name() == "MMapFileStorage" ||
                        storage_->name() == "MMapFileReadStorage");
  }

  // Provider snapshots can read directly into their final, budgeted arena.
  // NotImplemented requests the existing path when optional admission fails.
  int get_vector_snapshots(const uint64_t *keys, uint32_t count,
                           std::vector<IndexStorage::MemoryBlock> &blocks,
                           class ReusableReadScratch &scratch) const;
  int get_vector_snapshots(const uint64_t *keys, uint32_t count,
                           IndexProvider::VectorBlocks &blocks,
                           class ReusableReadScratch &scratch) const;

 private:
  template <typename Blocks>
  int get_directory_vectors_impl(const uint64_t *keys, uint32_t count,
                                 Blocks &blocks,
                                 const ProviderDirectory &directory,
                                 class ReusableReadScratch *scratch) const;
  template <typename Blocks>
  int get_vectors_by_key_impl(
      const uint64_t *keys, uint32_t count, Blocks &blocks,
      class ReusableReadScratch *scratch = nullptr) const;

 public:
  //! Create a new iterator
  IndexProvider::Iterator::Pointer creater_iterator() const;


  //! Set params
  void set_block_vector_count(uint32_t count) {
    meta_.header.block_vector_count = count;
  }

  void set_use_key_info_map(bool use_id_map) {
    use_key_info_map_ = use_id_map || use_external_vector_;
    LOG_DEBUG("use_key_info_map_: %d", (int)use_key_info_map_);
  }

  void set_use_external_vector(bool enabled) {
    use_external_vector_ = enabled;
    // External IDs are compactly persisted and need membership lookup even
    // when the caller disables the embedded direct-ID map.
    if (enabled) use_key_info_map_ = true;
    // Persist the physical layout independently of the logical vector meta.
    meta_.header.reserved_[0] = enabled ? 1 : 0;
  }

  // A null keys pointer denotes consecutive IDs starting at first_key.
  template <typename Allocator>
  void key_presence(const uint32_t *keys, size_t count, uint32_t first_key,
                    std::vector<uint8_t, Allocator> *present) const {
    present->resize(count);
    ailego::ReadLock lock(*key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    for (size_t i = 0; i < count; ++i) {
      const auto key = keys ? keys[i] : first_key + i;
      (*present)[i] = key_info_map_.find(key) != key_info_map_.end();
    }
  }

  bool contains_key(uint64_t key) const {
    std::shared_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
    return key_info_map_.find(key) != key_info_map_.end();
  }

  size_t registered_key_count() const {
    ailego::ReadLock lock(*key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    return external_keys_.size();
  }

  // Copy a bounded batch so source callbacks never run under the key lock.
  template <typename Allocator>
  void get_registered_keys(size_t offset, size_t count,
                           std::vector<uint64_t, Allocator> *keys) const {
    ailego::ReadLock lock(*key_info_map_lock_);
    std::lock_guard<ailego::ReadLock> guard(lock);
    offset = std::min(offset, external_keys_.size());
    count = std::min(count, external_keys_.size() - offset);
    auto begin = external_keys_.begin() + offset;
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
    filter_same_key_ = enabled;
  }

  //! Set the turbo quantizer
  void set_quantizer(const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
    quantizer_ = quantizer;
  }

  struct ReadError {
    int status;
  };

  //! Read a key without conflating a missing slot with a storage read error.
  //! A valid positional hole returns success with kInvalidKey.
  inline int get_key(uint32_t id, uint64_t *out) const {
    if (!out) {
      return IndexError_InvalidArgument;
    }
    if (id >= vector_count()) {
      return IndexError_OutOfRange;
    }
    return get_key_by_position(id, out);
  }

  inline uint64_t key(uint32_t id) const {
    uint64_t result = kInvalidKey;
    if (id >= vector_count()) return kInvalidKey;
    const int ret = get_key(id, &result);
    if (ret != 0)
      throw ReadError{ret == IndexError_NoMemory ? ret : IndexError_ReadData};
    return result;
  }

  inline void row_major_distance(const void *query, const void *feature,
                                 size_t fnum, float *out) const {
    const uint8_t *cur_feature = reinterpret_cast<const uint8_t *>(feature);
    if (quantizer_) {
      if (fnum > 1) {
        std::array<const void *, 32> dp_list;
        for (size_t start = 0; start < fnum; start += dp_list.size()) {
          const size_t count = std::min(dp_list.size(), fnum - start);
          for (size_t f = 0; f < count; ++f)
            dp_list[f] = cur_feature + (start + f) * index_meta_.element_size();
          quantizer_->calc_distance_dp_query_batch(
              dp_list.data(), static_cast<int>(count), query, out + start);
        }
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
                                 const uint32_t element_size);
  virtual int prepare_add_vector_with_id(
      uint32_t id, const void *query, uint32_t size,
      std::unique_ptr<IndexStreamer::PreparedAdd> *out);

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

  int get_vector_by_position(uint32_t id,
                             IndexStorage::MemoryBlock &block) const;

  int get_key_by_position(uint32_t id, uint64_t *key) const;

  size_t id_key_count() const {
    return vector_count();
  }

  bool use_key_info_map() const {
    return use_key_info_map_;
  }

 public:
  //! Disable them
  FlatStreamerEntity(const FlatStreamerEntity &) = delete;
  FlatStreamerEntity &operator=(const FlatStreamerEntity &) = delete;

 private:
  int search_batch_rows(const void *query, const IndexFilter &filter,
                        uint32_t *scan_count, IndexCandidateHeap *heap,
                        IndexContext::Stats *context_stats,
                        FlatSearchScratch *scratch, size_t batch_size) const;

  /*! Iterator of all the linear list
   */
  class Iterator : public IndexProvider::Iterator {
   public:
    //! Constructor
    Iterator(const FlatStreamerEntity::Pointer &entity)
        : entity_(entity), remaining_(entity->vector_count()) {
      this->read_next_block();
    }
    //! Retrieve pointer of data
    const void *data() const override {
      if (!is_valid()) return nullptr;
      if (entity_->storage_->vec_buffer_pool()) {
        return data_ ? data_ : read_vector();
      }
      return reinterpret_cast<const char *>(data_) +
             block_vector_index_ * entity_->index_meta_.element_size();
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
      if (entity_->storage_->vec_buffer_pool()) return key_;
      return keys_[block_vector_index_];
    }
    //! Next iterator
    void next() override {
      if (!is_valid() || --remaining_ == 0) return;
      if (++block_vector_index_ == block_vector_count_) {
        ++block_index_;
        this->read_next_block();
      } else if (entity_->storage_->vec_buffer_pool()) {
        read_key();
      }
    }

   private:
    //! Read next non-empty block
    void read_next_block();
    void read_key();
    const void *read_vector() const;

    //! Members
    std::string buffer_{};
    mutable std::vector<char, ailego::BudgetedAllocator<char>> row_;
    uint64_t key_{0};
    const FlatStreamerEntity::Pointer entity_;
    IndexStorage::MemoryBlock block_;
    mutable const void *data_{nullptr};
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
    {
      std::shared_lock<ailego::SharedMutex> lock(segments_mutex_);
      if (index < segments_.size()) return segments_[index];
    }
    // Lazy fill mutates the append-only directory. Release the read lock
    // before taking the write lock, and recheck after another writer ran.
    std::lock_guard<ailego::SharedMutex> lock(segments_mutex_);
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

  //! Load keys to keys map
  int load_segment_keys_to_map(BlockLocation block);

  // Positions are derived from block layout; only one prefix per segment.
  int resolve_key_locked(uint64_t key, VectorLocation *loc) const;

  bool locate_position(uint64_t id, VectorLocation *loc,
                       size_t *key_offset = nullptr) const;
  // Requires segments_mutex_; does not access the key map.
  bool locate_position_locked(uint64_t id, VectorLocation *loc,
                              size_t *key_offset = nullptr) const;

  Pointer clone_impl(bool copy_key_map, bool propagate_oom = false) const;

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

  //! Alloc a new block
  int alloc_block(const BlockLocation &next, BlockLocation *block);

  //! Add a record to a block
  int add_to_block(const BlockLocation &block, uint64_t key, const void *data,
                   size_t size, std::unique_lock<std::mutex> *lock = nullptr,
                   std::unique_ptr<IndexStreamer::PreparedAdd> *out = nullptr);
  int append_vector_with_id(uint32_t id, const void *query, uint32_t size,
                            std::unique_lock<std::mutex> &lock,
                            std::unique_ptr<IndexStreamer::PreparedAdd> *out);

 private:
  class PreparedVectorAdd;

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

  static void check_read_budget(const IndexStorage::Segment::Pointer &segment) {
    // The legacy block helpers return a short-read marker. Preserve budget
    // refusal before that marker becomes a generic read/format error; public
    // streamer entry points translate bad_alloc to IndexError_NoMemory.
    if (segment && segment->read_error() == IndexError_NoMemory)
      throw std::bad_alloc();
  }

  //! Get header block of an linear list
  int get_head_block(IndexStorage::MemoryBlock &header_block) const {
    auto hd_segment = get_segment(0);
    if (!hd_segment) {
      return IndexError_ReadData;
    }
    if (hd_segment->read(0, header_block, sizeof(BlockLocation)) !=
        sizeof(BlockLocation)) {
      LOG_ERROR("Failed to read head block location");
      check_read_budget(hd_segment);
      return -1;
    }
    return 0;
  }

  //! Get BlockHeader of the block
  int get_block_header(const BlockLocation &block,
                       IndexStorage::MemoryBlock &header_block) const {
    // The header is located in the end of a block to align features
    auto segment = this->get_segment(block.segment_id);
    ailego_assert_with(segment != nullptr, "Index Overflow");
    size_t off = this->get_block_header_offset(block.block_index);
    if (segment->read(off, header_block, sizeof(BlockHeader)) !=
        sizeof(BlockHeader)) {
      LOG_ERROR("Failed to read block header, off=%zu", off);
      check_read_budget(segment);
      return -1;
    }
    return 0;
  }
  int get_block_deletion_map(
      const BlockLocation &block,
      IndexStorage::MemoryBlock &deletion_map_block) const {
    auto segment = this->get_segment(block.segment_id);
    ailego_assert_with(segment != nullptr, "Index Overflow");
    size_t off = this->get_block_deletion_map_offset(block.block_index);
    if (segment->read(off, deletion_map_block, sizeof(DeletionMap)) !=
        sizeof(DeletionMap)) {
      LOG_ERROR("Failed to read deletion map, off=%zu", off);
      check_read_budget(segment);
      return -1;
    }
    return 0;
  }

  int get_block_keys(const BlockLocation &block,
                     IndexStorage::MemoryBlock &keys_block) const {
    auto segment = this->get_segment(block.segment_id);
    ailego_assert_with(segment != nullptr, "Index Overflow");
    size_t off = this->get_block_key_offset(block.block_index, 0);
    if (segment->read(off, keys_block,
                      block_vector_count() * sizeof(uint64_t)) !=
        block_vector_count() * sizeof(uint64_t)) {
      LOG_ERROR("Failed to read block header, off=%zu", off);
      check_read_budget(segment);
      return -1;
    }
    return 0;
  }

  int get_block_vectors(const BlockLocation &block,
                        IndexStorage::MemoryBlock &vector_block) const {
    auto segment = this->get_segment(block.segment_id);
    ailego_assert_with(segment != nullptr, "Index Overflow");
    size_t off = this->get_block_vector_offset(block.block_index, 0);
    if (segment->read(off, vector_block,
                      block_vector_count() * index_meta_.element_size()) !=
        block_vector_count() * index_meta_.element_size()) {
      LOG_ERROR("Failed to read block header, off=%zu", off);
      check_read_budget(segment);
      return -1;
    }
    return 0;
  }

 private:
  //! Constants
  static constexpr size_t kMaxSegmentId = std::numeric_limits<uint32_t>::max();
  static constexpr size_t kMaxBlockId = std::numeric_limits<uint32_t>::max();

  //! Members
  std::mutex mutex_{};
  // Protects the append-only segment directory and positional prefixes.
  // Loaded reads share the lock; reserve, publication and lazy fill exclude
  // other readers, independently of the serialized add path.
  // Open/close and initial loading require external lifecycle exclusion.
  mutable ailego::SharedMutex segments_mutex_{};
  std::atomic<uint64_t> directory_generation_{0};
  std::atomic<uint32_t> published_count_{0};
  // Distance loops repeatedly read this metadata. Keep it off the cache line
  // written by segment-cache locking in concurrent queries.
  alignas(AILEGO_CACHE_LINE_SIZE) IndexMeta index_meta_{};
  bool use_external_vector_{false};
  IndexStorage::Pointer storage_{};
  // Distance callbacks may capture the metric's state (for example MIPS).
  IndexMetric::Pointer metric_{};
  IndexMetric::MatrixDistance row_distance_{}, column_distance_{};
  IndexMetric::MatrixBatchDistance batch_distance_{};
  std::shared_ptr<zvec::turbo::Quantizer> quantizer_{};
  IndexMetric::DistanceBatchQueryPreprocessFunc batch_query_preprocess_{};
  size_t extra_values_size_{0};
  mutable ailego::BudgetedVector<IndexStorage::Segment::Pointer> segments_{};
  IndexStreamer::Stats &stats_;
  mutable std::shared_ptr<ailego::SharedMutex> key_info_map_lock_{};
  using KeyMap =
      std::unordered_map<uint64_t, VectorLocation, std::hash<uint64_t>,
                         std::equal_to<uint64_t>,
                         ailego::RetainedBlockAllocator<
                             std::pair<const uint64_t, VectorLocation>>>;
  // With the full map disabled, only non-positional keys need map entries.
  KeyMap key_info_map_{};
  std::atomic<bool> has_nonpositional_rows_{false};
  // Only external sources need an ordered directory for bounded random reads.
  // Mapped backing stays charged until the directory storage is released.
  std::vector<uint64_t, ailego::RetainedBlockAllocator<uint64_t>>
      external_keys_{key_info_map_.get_allocator()};

  // Reserve both bucket capacity and the node before publishing vector bytes.
  // Failed admission leaves the lookup table unchanged and releases the node.
  KeyMap::node_type prepare_key(uint64_t key, uint64_t ordinal) {
    if (!use_key_info_map_ && key == ordinal) return {};
    std::unique_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
    if (!use_key_info_map_) {
      has_nonpositional_rows_.store(true, std::memory_order_release);
      if (key == kInvalidKey) return {};
    }
    if (key_info_map_.find(key) != key_info_map_.end()) return {};
    if (use_external_vector_ &&
        external_keys_.size() == external_keys_.capacity())
      external_keys_.reserve(std::max(size_t{8}, external_keys_.size() * 2));
    // An empty libstdc++ map reports an initial bucket that has not been
    // allocated. Reserve before transferring the first extracted node.
    if (key_info_map_.empty() ||
        key_info_map_.size() + 1 >
            key_info_map_.bucket_count() * key_info_map_.max_load_factor())
      key_info_map_.reserve(std::max(size_t{8}, key_info_map_.size() * 2));
    KeyMap pending(key_info_map_.get_allocator());
    pending.emplace(key, VectorLocation{});
    return pending.extract(key);
  }
  void publish_key(uint64_t key, const VectorLocation &loc,
                   KeyMap::node_type pending, uint64_t ordinal) {
    if (!use_key_info_map_ && (key == ordinal || key == kInvalidKey)) return;
    std::unique_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
    if (pending) {
      pending.mapped() = loc;
      key_info_map_.insert(std::move(pending));
      // prepare_key admitted capacity before the persistent write.
      if (use_external_vector_) external_keys_.push_back(key);
    } else {
      key_info_map_.find(key)->second = loc;
    }
  }

  // Writers hold mutex_ and publish only after bytes and key are visible.
  void publish_vector_count() {
    published_count_.store(++meta_.header.total_vector_count,
                           std::memory_order_release);
  }

  ailego::BudgetedVector<uint64_t> segment_first_id_{};
  bool filter_same_key_{false};
  // Linear metadata only needs rewriting after creation or vector writes.
  bool meta_dirty_{false};
  bool use_key_info_map_{true};
  uint32_t vec_unit_size_{0};
  uint32_t vec_cols_{0};
  mutable std::string vec_buf_{};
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
  int add_vector_with_id(uint32_t id, const void *query,
                         uint32_t element_size) override;
  int prepare_add_vector_with_id(
      uint32_t id, const void *query, uint32_t size,
      std::unique_ptr<IndexStreamer::PreparedAdd> *out) override;

  int search(const void *query, const IndexFilter &filter, uint32_t *scan_count,
             IndexCandidateHeap *heap, IndexContext::Stats *context_stats,
             FlatSearchScratch *scratch, size_t batch_size) const override;
  int search_by_p_keys(const void *query, const std::vector<uint64_t> &p_keys,
                       const IndexFilter &filter, IndexCandidateHeap *heap,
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
  struct ContiguousStorage {
    ailego::BudgetedMappedBuffer vector_memory;
    size_t vector_stride{0};
    size_t vector_count{0};
    std::unordered_map<
        uint64_t, uint32_t, std::hash<uint64_t>, std::equal_to<uint64_t>,
        ailego::BudgetedAllocator<std::pair<const uint64_t, uint32_t>>>
        key_to_position{};
    ailego::BudgetedVector<uint64_t> position_to_key{};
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
                         IndexCandidateHeap *heap) const;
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
