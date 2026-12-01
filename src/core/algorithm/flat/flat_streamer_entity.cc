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

#include "flat_streamer_entity.h"
#include <cstdint>
#include <numeric>
#include <zvec/core/framework/index_error.h>
#include "utility/legacy_read_buffer.h"
#include "utility/reusable_read_scratch.h"
#include "flat_utility.h"

namespace zvec {
namespace core {
namespace {
IndexStorage::MemoryBlock AcquireProviderArena(ReusableReadScratch &scratch,
                                               size_t bytes, size_t count,
                                               size_t *stride) {
  constexpr size_t alignment = AILEGO_CACHE_LINE_SIZE;
  if (!bytes || bytes > SIZE_MAX - (alignment - 1)) throw std::bad_alloc();
  *stride = ailego_align(bytes, alignment);
  if (count > SIZE_MAX / *stride) throw std::bad_alloc();
  const size_t arena_bytes = count * *stride;
  auto allocate = [&] {
    auto backing = std::allocate_shared<ailego::BudgetedAlignedBuffer>(
        ailego::BudgetedAllocator<ailego::BudgetedAlignedBuffer>{}, arena_bytes,
        alignment);
    return IndexStorage::MemoryBlock::MakeSharedView(backing->data(), backing);
  };
  auto arena = ailego::MemoryLimitPool::get_instance().capacity()
                   ? scratch.acquire(arena_bytes, alignment, true, allocate)
                   : allocate();
  arena.scratch_size_ = arena_bytes;
  return arena;
}

template <typename Header>
int FetchInsertHeader(const IndexStorage::Segment::Pointer &segment,
                      size_t offset, Header &header) {
  if (!segment) return IndexError_ReadData;
  if (segment->fetch(offset, &header, sizeof(header)) == sizeof(header))
    return 0;
  return segment->read_error() == IndexError_NoMemory ? IndexError_NoMemory
                                                      : IndexError_ReadData;
}

// A search may add to a caller-owned heap. Bound the new selection using its
// current worst score, then merge only the winners through the existing heap.
void ResetBatchTopK(turbo::BatchTopK *topk, const IndexCandidateHeap &heap) {
  float bound = heap.threshold();
  bool strict = false;
  if (heap.full() && heap.front().score() <= bound) {
    bound = heap.front().score();
    strict = true;
  }
  topk->reset(heap.limit(), bound, strict);
}

void MergeBatchTopK(turbo::BatchTopK *topk, IndexCandidateHeap *heap) {
  topk->finish();
  for (size_t i = 0; i < topk->size(); ++i) {
    const auto candidate = topk->result(i);
    heap->emplace(candidate.id, candidate.score);
  }
}
}  // namespace

int FlatContiguousStreamerEntity::evaluate_distances(
    const ContiguousStorage &storage, const void *query,
    const std::vector<uint64_t> *p_keys, const IndexFilter &filter,
    size_t batch_size, FlatSearchScratch *scratch,
    IndexContext::Stats *context_stats, IndexCandidateHeap *heap) const {
  if (!storage.vector_memory.data() || !query || !scratch || batch_size == 0 ||
      !heap) {
    return IndexError_InvalidArgument;
  }

  auto &vector_ptrs = scratch->vector_ptrs;
  auto &extra_values = scratch->extra_values;
  auto &vector_keys = scratch->vector_keys;
  auto &distances = scratch->distances;
  auto &query_buffer = scratch->query_buffer;
  const size_t extra_size = extra_values_size();
  const bool has_extra_values = extra_size != 0;
  const size_t vector_data_size = meta().element_size() - extra_size;
  const void *batch_query = query;
  if (const auto &preprocess = batch_query_preprocess();
      preprocess != nullptr) {
    const size_t query_size = meta().element_size();
    query_buffer.resize(query_size);
    std::memcpy(query_buffer.data(), query, query_size);
    preprocess(query_buffer.data(), meta().dimension());
    batch_query = query_buffer.data();
  }
  vector_ptrs.clear();
  extra_values.clear();
  vector_keys.clear();
  vector_ptrs.reserve(batch_size);
  if (has_extra_values) extra_values.reserve(batch_size);
  vector_keys.reserve(batch_size);
  const size_t candidate_count = p_keys ? p_keys->size() : storage.vector_count;
  const bool use_topk = heap->limit() < candidate_count;
  auto &topk = scratch->batch_topk;
  if (use_topk) ResetBatchTopK(&topk, *heap);

  auto evaluate_batch = [&]() {
    if (vector_ptrs.empty()) {
      return;
    }
    distances.resize(vector_ptrs.size());
    if (quantizer()) {
      quantizer()->calc_distance_dp_query_batch(
          vector_ptrs.data(), static_cast<int>(vector_ptrs.size()), query,
          distances.data());
    } else {
      const auto &batch_distance_func = batch_distance();
      if (batch_distance_func) {
        batch_distance_func(vector_ptrs.data(), batch_query, vector_ptrs.size(),
                            meta().dimension(), distances.data(),
                            has_extra_values ? extra_values.data() : nullptr);
      } else {
        const auto &distance_func = distance();
        for (size_t i = 0; i < vector_ptrs.size(); ++i) {
          distance_func(query, vector_ptrs[i], meta().dimension(),
                        distances.data() + i);
        }
      }
    }
    if (context_stats) {
      *context_stats->mutable_dist_calced_count() += vector_ptrs.size();
    }
    if (use_topk) {
      topk.push_block(distances.data(), vector_keys.data(), vector_ptrs.size());
    } else {
      for (size_t i = 0; i < vector_ptrs.size(); ++i) {
        heap->emplace(vector_keys[i], distances[i]);
      }
    }
    vector_ptrs.clear();
    extra_values.clear();
    vector_keys.clear();
  };

  auto append = [&](uint64_t key, const void *vector) {
    vector_ptrs.push_back(vector);
    if (has_extra_values) {
      extra_values.push_back(static_cast<const char *>(vector) +
                             vector_data_size);
    }
    vector_keys.push_back(key);
    if (vector_ptrs.size() == batch_size) {
      evaluate_batch();
    }
  };

  if (p_keys) {
    for (uint64_t key : *p_keys) {
      if (filter.is_valid() && filter(key)) {
        continue;
      }
      if (const void *vector = get_vector_ptr_by_key(storage, key)) {
        append(key, vector);
      }
    }
  } else {
    for (size_t position = 0; position < storage.vector_count; ++position) {
      const uint64_t vector_key = storage.position_to_key.empty()
                                      ? position
                                      : storage.position_to_key[position];
      // Cache reconstruction omits deleted rows. Reject invalid keys before
      // invoking the user filter and count each remaining rejected row once.
      if (vector_key == kInvalidKey ||
          (filter.is_valid() && filter(vector_key))) {
        if (context_stats) {
          ++(*context_stats->mutable_filtered_count());
        }
        continue;
      }
      const void *vector = get_vector_ptr(storage, position);
      if (!vector) {
        if (context_stats) {
          ++(*context_stats->mutable_filtered_count());
        }
        continue;
      }
      append(vector_key, vector);
    }
  }
  evaluate_batch();
  if (use_topk) MergeBatchTopK(&topk, heap);
  return 0;
}

FlatStreamerEntity::FlatStreamerEntity(IndexStreamer::Stats &stats)
    : stats_(stats) {}

int FlatStreamerEntity::open(IndexStorage::Pointer storage,
                             const IndexMeta & /*mt*/) try {
  if (storage_) {
    LOG_ERROR("An storage instance is already opened");
    return IndexError_Duplicate;
  }
  directory_generation_.fetch_add(1, std::memory_order_release);
  // segments_[0] store the meta information of the linear list
  ailego_assert_with(segments_.size() == 0, "Invalid Size");

  key_info_map_lock_ = std::make_shared<ailego::SharedMutex>();
  key_info_map_.clear();
  has_nonpositional_rows_.store(false, std::memory_order_relaxed);
  external_keys_.clear();
  segment_first_id_.clear();

  vec_unit_size_ = IndexMeta::AlignSizeof(index_meta_.data_type());
  vec_cols_ = index_meta_.element_size() / vec_unit_size_;
  meta_.header.block_size =
      ailego_align(sizeof(BlockHeader) + sizeof(DeletionMap) +
                       (stored_vector_size() + sizeof(uint64_t)) *
                           meta_.header.block_vector_count,
                   32);

  if (storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID) ||
      storage->get(FLAT_LINEAR_META_SEG_ID)) {
    int ret = this->load_storage(storage);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to load storage index");
      return ret;
    }
  } else {
    int ret = this->init_storage(storage);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to init storage");
      return ret;
    }
  }

  storage_ = storage;

  //! Create the distance calculator
  if (!quantizer_) {
    auto metric = IndexFactory::CreateMetric(index_meta_.metric_name());
    if (!metric) {
      LOG_ERROR("Failed to create metric %s",
                index_meta_.metric_name().c_str());
      return IndexError_NoExist;
    }
    int ret = metric->init(index_meta_, index_meta_.metric_params());
    if (ret != 0) {
      LOG_ERROR("Failed to initialize metric %s",
                index_meta_.metric_name().c_str());
      return ret;
    }
    row_distance_ = metric->distance();
    column_distance_ =
        metric->distance_matrix(meta_.header.block_vector_count, 1);
    batch_distance_ = metric->batch_distance();
    batch_query_preprocess_ = metric->get_query_preprocess_func();
    extra_values_size_ = metric->extra_values_size_per_vector();
    if (extra_values_size_ != 0 &&
        extra_values_size_ >= index_meta_.element_size()) {
      LOG_ERROR("Invalid Flat vector layout, vector_size=%u extra_size=%zu",
                index_meta_.element_size(), extra_values_size_);
      return IndexError_InvalidArgument;
    }
    metric_ = std::move(metric);
  }

  LOG_DEBUG("Open storage %s done, metric=%s", storage_->name().c_str(),
            index_meta_.metric_name().c_str());

  return 0;
} catch (const ReadError &error) {
  return error.status;
} catch (const std::bad_alloc &) {
  segments_.clear();
  segment_first_id_.clear();
  key_info_map_.clear();
  external_keys_.clear();
  storage_.reset();
  return IndexError_NoMemory;
}

int FlatStreamerEntity::close() {
  directory_generation_.fetch_add(1, std::memory_order_release);
  segments_.clear();
  storage_.reset();
  key_info_map_lock_.reset();
  key_info_map_.clear();
  has_nonpositional_rows_.store(false, std::memory_order_relaxed);
  external_keys_.clear();
  segment_first_id_.clear();
  meta_.create_time = 0;
  meta_.update_time = 0;
  meta_.segment_count = 0;
  meta_.header.total_vector_count = 0;
  meta_.header.block_count = 0;
  meta_.header.block_size = 0;
  meta_.header.linear_body_size = 0;
  row_distance_ = nullptr;
  column_distance_ = nullptr;
  batch_distance_ = nullptr;
  batch_query_preprocess_ = nullptr;
  metric_.reset();
  extra_values_size_ = 0;
  meta_dirty_ = false;

  return 0;
}

int FlatStreamerEntity::flush_linear_meta() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!storage_ || !meta_dirty_) {
    return 0;
  }

  meta_.update_time = ailego::Realtime::Seconds();
  meta_.revision_id = stats_.revision_id();
  stats_.set_update_time(meta_.update_time);
  auto segment = storage_->get(FLAT_LINEAR_META_SEG_ID);
  if (ailego_unlikely(!segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (segment->write(0, &meta_, sizeof(meta_)) != sizeof(meta_)) {
    LOG_ERROR("Failed to write segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return segment->write_error();
  }

  meta_dirty_ = false;

  return 0;
}

int FlatStreamerEntity::flush(uint64_t checkpoint) {
  int ret = this->flush_linear_meta();
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  if (checkpoint != 0) {
    storage_->refresh(checkpoint);
  }
  ret = storage_->flush();
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to refresh storage for %s", IndexError::What(ret));
    return ret;
  }
  if (checkpoint != 0) {
    stats_.set_check_point(checkpoint);
  }

  return 0;
}

int FlatStreamerEntity::add(uint64_t key, const void *vec, size_t size) try {
  std::lock_guard<std::mutex> lock(mutex_);
  if (filter_same_key_ && key != kInvalidKey) {
    VectorLocation existing{};
    std::shared_lock<ailego::SharedMutex> key_lock(*key_info_map_lock_);
    const int status = resolve_key_locked(key, &existing);
    if (status == 0) return IndexError_Duplicate;
    if (status != IndexError_NoExist) return status;
  }
  if (size != static_cast<size_t>(index_meta_.element_size())) {
    LOG_ERROR("Failed to add, mismatch size %zu vs elemsize %u", size,
              index_meta_.element_size());
    return IndexError_Mismatch;
  }

  BlockLocation block;
  const int head_status = FetchInsertHeader(get_segment(0), 0, block);
  if (head_status != 0) return head_status;

  meta_dirty_ = true;
  if (!this->is_valid_block(block)) {
    int ret = this->alloc_block(block, &block);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
  }

  int ret = this->add_to_block(block, key, vec, size);
  if (ret == IndexError_IndexFull) {
    ret = this->alloc_block(block, &block);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
    ret = this->add_to_block(block, key, vec, size);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
  }
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  (*stats_.mutable_added_count())++;
  stats_.set_revision_id(meta_.revision_id + 1);

  return 0;
} catch (const ReadError &error) {
  return error.status;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::search(const void *query, const IndexFilter &filter,
                               uint32_t *scan_count, IndexCandidateHeap *heap,
                               IndexContext::Stats *context_stats,
                               FlatSearchScratch *scratch,
                               size_t batch_size) const {
  if (use_external_vector_) return IndexError_Unsupported;
  if ((quantizer_ || batch_distance_) &&
      index_meta_.major_order() == IndexMeta::MO_ROW &&
      heap->limit() < vector_count()) {
    if (scratch) {
      return search_batch_rows(query, filter, scan_count, heap, context_stats,
                               scratch, batch_size);
    }
    FlatSearchScratch local_scratch;
    return search_batch_rows(query, filter, scan_count, heap, context_stats,
                             &local_scratch, batch_size);
  }
  FlatSearchScratch local_scratch;
  if (!scratch) scratch = &local_scratch;
  scratch->distances.resize(block_vector_count());
  IndexStorage::MemoryBlock head_block;
  this->get_head_block(head_block);
  const BlockLocation *bl =
      reinterpret_cast<const BlockLocation *>(head_block.data());
  if (ailego_unlikely(bl == nullptr)) {
    LOG_ERROR("Failed to get block loc");
    return IndexError_ReadData;
  }

  BlockLocation block = *bl;

  while (this->is_valid_block(block)) {
    IndexStorage::MemoryBlock block_header_block;
    this->get_block_header(block, block_header_block);
    const BlockHeader *hd =
        reinterpret_cast<const BlockHeader *>(block_header_block.data());
    if (ailego_unlikely(hd == nullptr)) {
      LOG_ERROR("Failed to get block header");
      return IndexError_ReadData;
    }

    if (hd->vector_count > 0) {
      *scan_count += hd->vector_count;
      IndexStorage::MemoryBlock deletion_map_block;
      this->get_block_deletion_map(block, deletion_map_block);
      const DeletionMap *deletion_map =
          reinterpret_cast<const DeletionMap *>(deletion_map_block.data());
      if (!deletion_map) return IndexError_ReadData;
      if (filter.is_valid() || deletion_map->is_dirty()) {
        int ret =
            this->search_block(query, block, hd, 1.0, filter, deletion_map,
                               heap, context_stats, scratch->distances.data());
        if (ret != 0) return ret;
      } else {
        *(context_stats->mutable_dist_calced_count()) += hd->vector_count;
        int ret = this->search_block(query, block, hd, 1.0, heap,
                                     scratch->distances.data());
        if (ret != 0) return ret;
      }
    }
    block = hd->next;
  }
  return 0;
}

int FlatStreamerEntity::search_batch_rows(
    const void *query, const IndexFilter &filter, uint32_t *scan_count,
    IndexCandidateHeap *heap, IndexContext::Stats *context_stats,
    FlatSearchScratch *scratch, size_t batch_size) const {
  const size_t stride = index_meta_.element_size();
  const size_t block_rows = block_vector_count();
  const size_t block_size = linear_block_size();
  const size_t metadata_size = sizeof(DeletionMap) + sizeof(BlockHeader);
  if (stride == 0 || block_rows == 0 || block_rows > 32 ||
      block_size < metadata_size ||
      block_rows > (block_size - metadata_size) / (stride + sizeof(uint64_t))) {
    return IndexError_InvalidFormat;
  }
  BlockLocation block;
  {
    IndexStorage::MemoryBlock head;
    if (get_head_block(head) != 0 || !head.data()) return IndexError_ReadData;
    std::memcpy(&block, head.data(), sizeof(block));
  }
  if (!is_valid_block(block)) return 0;

  const size_t capacity =
      std::max(size_t{1},
               std::min(batch_size ? batch_size : block_rows, vector_count()));
  auto &pointers = scratch->vector_ptrs;
  auto &keys = scratch->vector_keys;
  auto &distances = scratch->distances;
  auto &extra_values = scratch->extra_values;
  const bool has_extra_values = !quantizer_ && extra_values_size_ != 0;
  const size_t vector_data_size = stride - extra_values_size_;
  const void *batch_query = query;
  if (!quantizer_ && batch_query_preprocess_) {
    auto &query_buffer = scratch->query_buffer;
    query_buffer.resize(stride);
    std::memcpy(query_buffer.data(), query, stride);
    batch_query_preprocess_(query_buffer.data(), index_meta_.dimension());
    batch_query = query_buffer.data();
  }
  if (pointers.size() < capacity) pointers.resize(capacity);
  if (keys.size() < capacity) keys.resize(capacity);
  if (distances.size() < capacity) distances.resize(capacity);
  if (has_extra_values && extra_values.size() < capacity)
    extra_values.resize(capacity);
  auto &topk = scratch->batch_topk;
  ResetBatchTopK(&topk, *heap);
  size_t count = 0;
  auto flush = [&]() {
    if (count == 0) return;
    if (quantizer_) {
      if (count == 1) {
        distances[0] = quantizer_->calc_distance_dp_query(pointers[0], query);
      } else {
        quantizer_->calc_distance_dp_query_batch(
            pointers.data(), static_cast<int>(count), query, distances.data());
      }
    } else {
      batch_distance_(pointers.data(), batch_query, count,
                      index_meta_.dimension(), distances.data(),
                      has_extra_values ? extra_values.data() : nullptr);
    }
    *context_stats->mutable_dist_calced_count() += count;
    topk.push_block(distances.data(), keys.data(), count);
    count = 0;
  };

  IndexStorage::Segment::Pointer segment;
  uint32_t segment_id = 0;
  const uint8_t *base = nullptr;
  while (is_valid_block(block)) {
    if (block.segment_id != segment_id) {
      segment_id = block.segment_id;
      segment = get_segment(segment_id);
      if (!segment) return IndexError_ReadData;
      base = segment->base_data();
    }
    const size_t offset = get_block_offset(block.block_index);
    if (offset > segment->data_size() ||
        block_size > segment->data_size() - offset) {
      return IndexError_ReadData;
    }
    IndexStorage::MemoryBlock data;
    const uint8_t *body = base ? base + offset : nullptr;
    if (!body) {
      if (segment->read(offset, data, block_size) != block_size || !data.data())
        return segment->read_error();
      body = static_cast<const uint8_t *>(data.data());
    }
    BlockHeader header;
    DeletionMap deleted;
    std::memcpy(&header, body + block_size - sizeof(header), sizeof(header));
    std::memcpy(deleted.bitset.data(), body + block_size - metadata_size,
                sizeof(deleted));
    if (header.vector_count > block_rows) return IndexError_ReadData;
    *scan_count += header.vector_count;
    for (size_t row = 0; row < header.vector_count; ++row) {
      uint64_t key;
      std::memcpy(&key, body + block_rows * stride + row * sizeof(key),
                  sizeof(key));
      // User filters see only live, valid keys. Each rejected row contributes
      // once to filtered_count; only accepted rows reach the distance counter.
      if (key == kInvalidKey || deleted.test(row) ||
          (filter.is_valid() && filter(key))) {
        ++(*context_stats->mutable_filtered_count());
        continue;
      }
      pointers[count] = body + row * stride;
      if (has_extra_values) {
        extra_values[count] = body + row * stride + vector_data_size;
      }
      keys[count] = key;
      if (++count == capacity) flush();
    }
    // Stable mappings are owned by the entity's segment cache. Other rows
    // must be consumed before this MemoryBlock is released; never copy them
    // into an arena just to fill a batch.
    if (!base) flush();
    block = header.next;
  }
  flush();
  MergeBatchTopK(&topk, heap);
  return 0;
}

int FlatStreamerEntity::search_by_p_keys(const void *query,
                                         const std::vector<uint64_t> &p_keys,
                                         const IndexFilter &filter,
                                         IndexCandidateHeap *heap,
                                         FlatSearchScratch * /*scratch*/,
                                         size_t /*batch_size*/) const {
  if (use_external_vector_) return IndexError_Unsupported;
  for (uint64_t key : p_keys) {
    if (filter.is_valid() && filter(key)) {
      continue;
    }
    IndexStorage::MemoryBlock block;
    int ret = get_vector_by_key(key, block);
    if (ret == IndexError_NoExist) continue;
    if (ret != 0) return ret;
    dist_t distance = 0;
    row_major_distance(query, block.data(), 1, &distance);
    heap->emplace(key, distance);
  }
  return 0;
}

//! Search in a block
int FlatStreamerEntity::search_block(const void *query, const BlockLocation &bl,
                                     const BlockHeader *hd, float norm_val,
                                     IndexCandidateHeap *heap,
                                     float *distances) const {
  IndexStorage::MemoryBlock vecs_block;
  this->get_block_vectors(bl, vecs_block);
  const char *vecs = reinterpret_cast<const char *>(vecs_block.data());
  IndexStorage::MemoryBlock keys_block;
  this->get_block_keys(bl, keys_block);
  const uint64_t *keys = reinterpret_cast<const uint64_t *>(keys_block.data());
  if (!vecs || !keys) return IndexError_ReadData;
  row_major_distance(query, vecs, hd->vector_count, distances);
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keys[k] != kInvalidKey) {
      heap->emplace(keys[k], distances[k] * norm_val);
    }
  }
  return 0;
}

//! Search in a block with filter
int FlatStreamerEntity::search_block(const void *query, const BlockLocation &bl,
                                     const BlockHeader *hd, float norm_val,
                                     const IndexFilter &filter,
                                     const DeletionMap *deletion_map,
                                     IndexCandidateHeap *heap,
                                     IndexContext::Stats *context_stats,
                                     float *distances) const {
  IndexStorage::MemoryBlock vecs_block;
  this->get_block_vectors(bl, vecs_block);
  const char *vecs = reinterpret_cast<const char *>(vecs_block.data());
  IndexStorage::MemoryBlock keys_block;
  this->get_block_keys(bl, keys_block);
  const uint64_t *keys = reinterpret_cast<const uint64_t *>(keys_block.data());

  if (!vecs || !keys) return IndexError_ReadData;
  DeletionMap keeps;
  for (size_t k = 0; k < hd->vector_count; ++k) {
    const bool condition1 = !deletion_map->test(k);
    const bool condition2 = filter.is_valid() ? !filter(keys[k]) : true;
    const bool condition3 = keys[k] != kInvalidKey;
    if (condition1 && condition2 && condition3) {
      keeps.set(k);
    }
  }
  if (!keeps.is_dirty()) {
    (*context_stats->mutable_filtered_count()) += hd->vector_count;
    return 0;
  }
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keeps.test(k)) {
      auto cur_vec = vecs + index_meta_.element_size() * k;
      row_major_distance(query, cur_vec, 1, distances + k);
      ++(*context_stats->mutable_dist_calced_count());
    }
  }
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keeps.test(k)) {
      heap->emplace(keys[k], distances[k] * norm_val);
    } else {
      ++(*context_stats->mutable_filtered_count());
    }
  }
  return 0;
}

int FlatStreamerEntity::search_bf(const void *query, const IndexFilter &filter,
                                  IndexCandidateHeap *heap,
                                  IndexContext::Stats *context_stats) const {
  uint32_t scan_count = 0;
  return this->search(query, filter, &scan_count, heap, context_stats);
}

FlatStreamerEntity::Pointer FlatStreamerEntity::clone() const {
  return clone_impl(true);
}

FlatStreamerEntity::Pointer FlatStreamerEntity::clone_impl(
    bool copy_key_map, bool propagate_oom) const try {
  ailego::BudgetedVector<IndexStorage::Segment::Pointer> segments;
  ailego::BudgetedVector<uint64_t> first_ids;
  {
    std::shared_lock<ailego::SharedMutex> lock(segments_mutex_);
    segments = segments_;
    first_ids = segment_first_id_;
  }
  // Storage operations do not need to hold the cache lock.
  for (size_t i = 0; i < segments.size(); ++i) {
    segments[i] = segments[i]->clone();
    if (!segments[i]) {
      LOG_ERROR("Failed to clone segment, index=%zu", i);
      return nullptr;
    }
  }
  auto entity = std::unique_ptr<FlatStreamerEntity>(
      new (std::nothrow) FlatStreamerEntity(stats_));
  if (!entity) {
    LOG_ERROR("Failed to New FlatStreamerEntity object");
    if (propagate_oom) throw std::bad_alloc();
    return nullptr;
  }
  entity->use_external_vector_ = this->use_external_vector_;
  entity->index_meta_ = this->index_meta_;
  entity->storage_ = this->storage_;
  // entity->reformer_ = this->reformer_;
  entity->segments_ = std::move(segments);
  entity->meta_ = this->meta_;
  entity->quantizer_ = this->quantizer_;
  entity->key_info_map_lock_ = this->key_info_map_lock_;
  if (copy_key_map) {
    std::shared_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
    entity->key_info_map_ = this->key_info_map_;
    entity->external_keys_ = this->external_keys_;
    entity->has_nonpositional_rows_.store(
        has_nonpositional_rows_.load(std::memory_order_acquire),
        std::memory_order_relaxed);
  }
  entity->segment_first_id_ = std::move(first_ids);
  entity->use_key_info_map_ = this->use_key_info_map_;
  entity->filter_same_key_ = this->filter_same_key_;
  entity->vec_unit_size_ = this->vec_unit_size_;
  entity->vec_cols_ = this->vec_cols_;
  return FlatStreamerEntity::Pointer(std::move(entity));
} catch (const std::bad_alloc &) {
  if (propagate_oom) throw;
  return nullptr;
}

int FlatStreamerEntity::get_vector_by_position(
    uint32_t id, IndexStorage::MemoryBlock &block) const {
  VectorLocation loc{};
  if (!locate_position(id, &loc)) return -1;
  auto segment = this->get_segment(loc.segment_id);
  if (!segment ||
      segment->read(loc.offset, block, index_meta_.element_size()) !=
          index_meta_.element_size()) {
    LOG_ERROR("Failed to read vector by position, id=%u size=%u", id,
              index_meta_.element_size());
    return segment ? segment->read_error() : IndexError_ReadData;
  }
  return 0;
}

int FlatStreamerEntity::get_key_by_position(uint32_t id, uint64_t *key) const {
  VectorLocation loc{};
  size_t key_offset = 0;
  if (!key || !locate_position(id, &loc, &key_offset)) return -1;
  auto segment = get_segment(loc.segment_id);
  IndexStorage::MemoryBlock key_block;
  if (!segment ||
      segment->read(key_offset, key_block, sizeof(*key)) != sizeof(*key) ||
      !key_block.data()) {
    LOG_ERROR("Failed to read Flat key by position, id=%u", id);
    return segment ? segment->read_error() : IndexError_ReadData;
  }
  std::memcpy(key, key_block.data(), sizeof(*key));
  return 0;
}

int FlatContiguousStreamerEntity::search(
    const void *query, const IndexFilter &filter, uint32_t *scan_count,
    IndexCandidateHeap *heap, IndexContext::Stats *context_stats,
    FlatSearchScratch *scratch, size_t batch_size) const {
  auto storage = load_contiguous_storage();
  if (!storage) {
    return FlatStreamerEntity::search(query, filter, scan_count, heap,
                                      context_stats, scratch, batch_size);
  }

  FlatSearchScratch local_scratch;
  if (!scratch) {
    scratch = &local_scratch;
  }
  if (batch_size == 0) {
    batch_size = block_vector_count();
  }
  if (scan_count) {
    *scan_count += storage->vector_count;
  }
  return evaluate_distances(*storage, query, nullptr, filter, batch_size,
                            scratch, context_stats, heap);
}

int FlatContiguousStreamerEntity::search_by_p_keys(
    const void *query, const std::vector<uint64_t> &p_keys,
    const IndexFilter &filter, IndexCandidateHeap *heap,
    FlatSearchScratch *scratch, size_t batch_size) const {
  auto storage = load_contiguous_storage();
  if (!storage) {
    return FlatStreamerEntity::search_by_p_keys(query, p_keys, filter, heap,
                                                scratch, batch_size);
  }

  FlatSearchScratch local_scratch;
  if (!scratch) {
    scratch = &local_scratch;
  }
  if (batch_size == 0) {
    batch_size = block_vector_count();
  }
  return evaluate_distances(*storage, query, &p_keys, filter, batch_size,
                            scratch, nullptr, heap);
}

int FlatStreamerEntity::search_by_p_keys_fast(
    const void * /*query*/, const std::vector<uint64_t> & /*keys*/,
    int64_t * /*output_ids*/, float * /*output_scores*/, size_t /*topk*/,
    FlatSearchScratch * /*scratch*/) const {
  return IndexError_NotImplemented;
}

int FlatContiguousStreamerEntity::search_by_p_keys_fast(
    const void *query, const std::vector<uint64_t> &keys, int64_t *output_ids,
    float *output_scores, size_t topk, FlatSearchScratch *scratch) const {
  if (!query || !output_ids || topk == 0 || !scratch) {
    return IndexError_InvalidArgument;
  }
  // Hold the same immutable generation for pointer lookup and evaluation.
  // A concurrent degrade/add cannot free its rows while this call is active.
  auto storage = load_contiguous_storage();
  if (!storage || !storage->vector_memory.data() || keys.size() < topk ||
      (quantizer() &&
       keys.size() > static_cast<size_t>(std::numeric_limits<int>::max()))) {
    return IndexError_NotImplemented;
  }
  auto &ptrs = scratch->vector_ptrs;
  auto &extras = scratch->extra_values;
  auto &distances = scratch->distances;
  const size_t count = keys.size();
  const size_t extra_size = extra_values_size();
  const bool has_extras = extra_size != 0;
  const size_t vector_data_size = meta().element_size() - extra_size;
  ptrs.resize(count);
  extras.resize(has_extras ? count : 0);
  distances.resize(count);
  for (size_t i = 0; i < count; ++i) {
    ptrs[i] = get_vector_ptr_by_key(*storage, keys[i]);
    if (!ptrs[i]) return IndexError_NotImplemented;
    if (has_extras) {
      extras[i] = static_cast<const char *>(ptrs[i]) + vector_data_size;
    }
  }
  // Use the same prepared-query dispatch as the regular Flat search.
  if (quantizer()) {
    quantizer()->calc_distance_dp_query_batch(
        ptrs.data(), static_cast<int>(count), query, distances.data());
  } else {
    const void *batch_query = query;
    if (const auto &preprocess = batch_query_preprocess();
        preprocess != nullptr) {
      auto &buffer = scratch->query_buffer;
      buffer.resize(meta().element_size());
      std::memcpy(buffer.data(), query, buffer.size());
      preprocess(buffer.data(), meta().dimension());
      batch_query = buffer.data();
    }
    if (const auto &batch = batch_distance(); batch) {
      batch(ptrs.data(), batch_query, count, meta().dimension(),
            distances.data(), has_extras ? extras.data() : nullptr);
    } else {
      for (size_t i = 0; i < count; ++i) {
        distance()(query, ptrs[i], meta().dimension(), distances.data() + i);
      }
    }
  }
  // Use the same heap operations and score-only ordering as IndexCandidateHeap,
  // with lightweight key/score entries rather than full result documents.
  ailego::KeyValueHeap<uint64_t, float> documents(topk);
  for (size_t i = 0; i < count; ++i) {
    // Match the regular heap: NaN and positive overflow are not candidates.
    // Let that path decide the result count without modifying caller output.
    if (!(distances[i] <= std::numeric_limits<float>::max())) {
      return IndexError_NotImplemented;
    }
    documents.emplace(keys[i], distances[i]);
  }
  documents.sort();
  for (size_t i = 0; i < topk; ++i) {
    output_ids[i] = static_cast<int64_t>(documents[i].first);
    if (output_scores) output_scores[i] = documents[i].second;
  }
  return 0;
}

int FlatContiguousStreamerEntity::build_contiguous_memory() try {
  degrade_to_mmap();

  const size_t count = use_key_info_map() ? id_key_count() : vector_count();
  if (count == 0) {
    return 0;
  }

  const size_t vector_size = meta().element_size();
  const size_t stride =
      (vector_size + kVectorAlignment - 1) & ~(kVectorAlignment - 1);
  if (stride && count > (std::numeric_limits<size_t>::max() -
                         ailego::MemoryHelper::AlignHugePageSize(1)) /
                            stride)
    return IndexError_NoMemory;
  const size_t data_size = count * stride;
  const size_t allocation_size =
      ailego::MemoryHelper::AlignHugePageSize(data_size);
  auto storage = std::allocate_shared<ContiguousStorage>(
      ailego::BudgetedAllocator<ContiguousStorage>{});
  if (storage->vector_memory.resize(allocation_size) != 0) {
    return IndexError_NoMemory;
  }
  storage->vector_memory.advise_huge_pages();
  char *raw = storage->vector_memory.data();
  storage->vector_stride = stride;
  storage->vector_count = count;

  size_t position = 0;
  const auto publish_key = [&](uint64_t key) {
    if (storage->position_to_key.empty() && key != position) {
      storage->position_to_key.reserve(count);
      storage->position_to_key.resize(position);
      std::iota(storage->position_to_key.begin(),
                storage->position_to_key.end(), uint64_t{0});
    }
    if (key != position || !storage->position_to_key.empty()) {
      storage->position_to_key.push_back(key);
    }
    ++position;
  };
  for (uint32_t id = 0; id < count; ++id) {
    IndexStorage::MemoryBlock block;
    uint64_t vector_key = kInvalidKey;
    int ret = get_key(id, &vector_key);
    if (ret != 0) {
      return ret == IndexError_NoMemory ? ret : IndexError_ReadData;
    }
    if (use_key_info_map()) {
      // Deleted rows are absent from the rebuilt key map. Keep an invalid
      // key slot for its established filtering statistics, without reading it.
      if (vector_key == kInvalidKey) {
        publish_key(kInvalidKey);
        continue;
      }
      if (!contains_key(vector_key)) continue;
      ret = FlatStreamerEntity::get_vector_by_key(vector_key, block);
    } else {
      ret = get_vector_by_position(id, block);
    }
    if (ret != 0 || block.data() == nullptr) {
      LOG_ERROR("Failed to load Flat vector into contiguous memory, id=%u", id);
      return ret == IndexError_NoMemory ? ret : IndexError_ReadData;
    }
    std::memcpy(raw + position * stride, block.data(), vector_size);
    publish_key(vector_key);
  }

  storage->vector_count = position;
  if (!storage->position_to_key.empty()) {
    if (use_key_info_map()) storage->key_to_position.reserve(position);
    for (size_t i = 0; i < position; ++i) {
      const auto key = storage->position_to_key[i];
      if (key != kInvalidKey && (use_key_info_map() || key != i))
        storage->key_to_position[key] = i;
    }
  }

  std::atomic_store_explicit(
      &contiguous_storage_,
      std::shared_ptr<const ContiguousStorage>(std::move(storage)),
      std::memory_order_release);
  LOG_INFO(
      "Built Flat contiguous memory: vectors=%zu vector_size=%zu "
      "vector_stride=%zu memory=%zu",
      count, vector_size, stride, allocation_size);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

void FlatContiguousStreamerEntity::degrade_to_mmap() {
  std::shared_ptr<const ContiguousStorage> empty;
  auto storage = std::atomic_exchange_explicit(
      &contiguous_storage_, std::move(empty), std::memory_order_acq_rel);
  if (storage) {
    LOG_INFO("Flat contiguous entity degraded to mmap mode for insertion");
  }
}

int FlatContiguousStreamerEntity::close() {
  degrade_to_mmap();
  return FlatStreamerEntity::close();
}

int FlatContiguousStreamerEntity::add(uint64_t key, const void *vec,
                                      size_t size) {
  degrade_to_mmap();
  return FlatStreamerEntity::add(key, vec, size);
}

int FlatContiguousStreamerEntity::add_vector_with_id(uint32_t id,
                                                     const void *query,
                                                     uint32_t element_size) {
  degrade_to_mmap();
  return FlatStreamerEntity::add_vector_with_id(id, query, element_size);
}

int FlatContiguousStreamerEntity::prepare_add_vector_with_id(
    uint32_t id, const void *query, uint32_t size,
    std::unique_ptr<IndexStreamer::PreparedAdd> *out) try {
  // Readers retain their immutable generation. New queries must use storage
  // before a prepared insert can publish another row; cancellation still
  // leaves the target vector unpublished.
  degrade_to_mmap();
  return FlatStreamerEntity::prepare_add_vector_with_id(id, query, size, out);
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

const void *FlatContiguousStreamerEntity::get_vector_ptr_by_key(
    const ContiguousStorage &storage, uint64_t key) const {
  if (storage.position_to_key.empty()) {
    return key < storage.vector_count ? get_vector_ptr(storage, key) : nullptr;
  }
  auto it = storage.key_to_position.find(key);
  if (it != storage.key_to_position.end())
    return get_vector_ptr(storage, it->second);
  if (!use_key_info_map() && key < storage.position_to_key.size() &&
      storage.position_to_key[key] == key && key != kInvalidKey)
    return get_vector_ptr(storage, key);
  return nullptr;
}

const void *FlatContiguousStreamerEntity::get_vector_ptr(
    const ContiguousStorage &storage, size_t position) const {
  if (!storage.vector_memory.data() || position >= storage.vector_count) {
    return nullptr;
  }
  return storage.vector_memory.data() + position * storage.vector_stride;
}

const void *FlatStreamerEntity::get_vector_by_key(uint64_t key) const {
  if (use_external_vector_) return nullptr;
  // Keep the legacy pointer valid until the next call on this thread.
  static thread_local LegacyReadBuffer buffer;
  IndexStorage::MemoryBlock block;
  return get_vector_by_key(key, block) == 0
             ? buffer.assign(block, index_meta_.element_size())
             : nullptr;
}

int FlatStreamerEntity::get_vector_by_key(
    const uint64_t key, IndexStorage::MemoryBlock &block) const try {
  block.reset();
  if (use_external_vector_) return IndexError_Unsupported;
  VectorLocation loc{};
  std::shared_lock<ailego::SharedMutex> key_lock(*key_info_map_lock_);
  const int status = resolve_key_locked(key, &loc);
  if (status != 0) return status;
  const bool copy =
      !use_key_info_map_ && key_info_map_.find(key) != key_info_map_.end();
  if (use_key_info_map_) key_lock.unlock();

  auto segment = this->get_segment(loc.segment_id);
  if (!segment) return IndexError_ReadData;
  const size_t size = index_meta_.element_size();
  if (copy) {
    // A later positional write can replace this row with a different key.
    auto snapshot = IndexStorage::MemoryBlock::AllocateOwned(size);
    if (segment->fetch(loc.offset, snapshot.data_, size) != size)
      return segment->read_error();
    block = std::move(snapshot);
  } else if (segment->read(loc.offset, block, size) != size) {
    return segment->read_error();
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::resolve_key_locked(uint64_t key,
                                           VectorLocation *loc) const {
  if (key == kInvalidKey) return IndexError_NoExist;
  const auto mapped = key_info_map_.find(key);
  if (mapped != key_info_map_.end()) {
    *loc = mapped->second;
    return 0;
  }
  if (use_key_info_map_) return IndexError_NoExist;
  size_t key_offset;
  if (!locate_position(key, loc, &key_offset)) return IndexError_NoExist;
  if (!has_nonpositional_rows_.load(std::memory_order_acquire)) return 0;
  const auto segment = get_segment(loc->segment_id);
  uint64_t stored_key;
  if (!segment || segment->fetch(key_offset, &stored_key, sizeof(stored_key)) !=
                      sizeof(stored_key))
    return segment ? segment->read_error() : IndexError_ReadData;
  return stored_key == key ? 0 : IndexError_NoExist;
}

int FlatStreamerEntity::get_vectors_by_key(
    const uint64_t *keys, uint32_t count,
    std::vector<IndexStorage::MemoryBlock> &blocks) const {
  return get_vectors_by_key_impl(keys, count, blocks);
}
int FlatStreamerEntity::get_vectors_by_key(
    const uint64_t *keys, uint32_t count,
    IndexProvider::VectorBlocks &blocks) const {
  return get_vectors_by_key_impl(keys, count, blocks);
}

std::unique_ptr<FlatStreamerEntity::ProviderDirectory>
FlatStreamerEntity::prepare_provider_directory(uint64_t count) const try {
  if (!count || use_key_info_map_ || use_external_vector_ || !storage_ ||
      has_nonpositional_rows_.load(std::memory_order_acquire))
    return nullptr;
  // The existing positional directory is append-only. Retain only its current
  // prefix; new positions and changed modes/generations use the original path.
  std::shared_lock<ailego::SharedMutex> lock(segments_mutex_);
  if (count > vector_count() || segments_.size() < 2 ||
      segments_.size() != segment_first_id_.size() || segments_.size() > 512)
    return nullptr;
  ailego::MemoryReservation metadata;
  std::unique_ptr<ProviderDirectory> view;
  metadata.add_for_allocation(sizeof(ProviderDirectory), [&] {
    view = std::make_unique<ProviderDirectory>();
  });
  view->metadata = std::move(metadata);
  view->storage = storage_;
  view->segments = segments_;
  view->first_ids = segment_first_id_;
  view->generation = directory_generation_.load(std::memory_order_acquire);
  view->count = count;
  view->block_bytes = linear_block_size();
  view->row_bytes = index_meta_.element_size();
  view->rows_per_block = block_vector_count();
  return view;
} catch (const std::bad_alloc &) {
  return nullptr;
}

int FlatStreamerEntity::get_directory_vectors(
    const uint64_t *keys, uint32_t count,
    std::vector<IndexStorage::MemoryBlock> &blocks,
    const ProviderDirectory &directory, ReusableReadScratch *scratch) const {
  return get_directory_vectors_impl(keys, count, blocks, directory, scratch);
}
int FlatStreamerEntity::get_directory_vectors(
    const uint64_t *keys, uint32_t count, IndexProvider::VectorBlocks &blocks,
    const ProviderDirectory &directory, ReusableReadScratch *scratch) const {
  return get_directory_vectors_impl(keys, count, blocks, directory, scratch);
}

template <typename Blocks>
int FlatStreamerEntity::get_directory_vectors_impl(
    const uint64_t *keys, uint32_t count, Blocks &blocks,
    const ProviderDirectory &view, ReusableReadScratch *scratch) const try {
  if (use_key_info_map_ || use_external_vector_ || !storage_ ||
      has_nonpositional_rows_.load(std::memory_order_acquire) ||
      directory_generation_.load(std::memory_order_acquire) !=
          view.generation ||
      view.count > vector_count() ||
      view.row_bytes != index_meta_.element_size() ||
      view.block_bytes != linear_block_size() ||
      view.rows_per_block != block_vector_count())
    return IndexError_NotImplemented;
  for (uint32_t i = 0; i < count; ++i)
    if (keys[i] >= view.count) return IndexError_NotImplemented;
  IndexProvider::resize_blocks(blocks, count);
  IndexStorage::MemoryBlock arena;
  size_t stride = 0;
  if (scratch && count)
    arena = AcquireProviderArena(*scratch, view.row_bytes, count, &stride);
  for (uint32_t i = 0; i < count; ++i) {
    auto upper = std::upper_bound(view.first_ids.begin() + 1,
                                  view.first_ids.end(), keys[i]);
    const size_t segment_index = upper - view.first_ids.begin() - 1;
    const auto &segment = view.segments[segment_index];
    const uint64_t local = keys[i] - view.first_ids[segment_index];
    const size_t block = local / view.rows_per_block;
    if (!segment || block >= segment->data_size() / view.block_bytes)
      return IndexError_NotImplemented;
    const size_t offset = block * view.block_bytes +
                          (local % view.rows_per_block) * view.row_bytes;
    size_t read;
    if (scratch) {
      auto snapshot = arena.share_scratch_slice(i * stride, view.row_bytes);
      read = segment->fetch(offset, snapshot.data_, view.row_bytes);
      if (read == view.row_bytes) blocks[i] = std::move(snapshot);
    } else {
      read = segment->read(offset, blocks[i], view.row_bytes);
    }
    if (read != view.row_bytes) return segment->read_error();
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::get_vector_snapshots(
    const uint64_t *keys, uint32_t count,
    std::vector<IndexStorage::MemoryBlock> &blocks,
    ReusableReadScratch &scratch) const {
  return get_vectors_by_key_impl(keys, count, blocks, &scratch);
}

int FlatStreamerEntity::get_vector_snapshots(
    const uint64_t *keys, uint32_t count, IndexProvider::VectorBlocks &blocks,
    ReusableReadScratch &scratch) const {
  return get_vectors_by_key_impl(keys, count, blocks, &scratch);
}

template <typename Blocks>
int FlatStreamerEntity::get_vectors_by_key_impl(
    const uint64_t *keys, uint32_t count, Blocks &blocks,
    ReusableReadScratch *scratch) const try {
  if (use_external_vector_) return IndexError_Unsupported;
  // Most graph expansions contain at most the configured degree (100 by
  // default). A bounded inline workspace avoids process-budget admission on
  // every batch; unusually large public batches retain the charged fallback.
  constexpr size_t kInlineBatch = 128;
  std::array<VectorLocation, kInlineBatch> inline_locations;
  ailego::BudgetedVector<VectorLocation> overflow_locations;
  auto *locations = inline_locations.data();
  if (count > kInlineBatch) {
    overflow_locations.resize(count);
    locations = overflow_locations.data();
  }
  std::shared_lock<ailego::SharedMutex> key_lock(*key_info_map_lock_);
  const bool lookup_keys = use_key_info_map_ || has_nonpositional_rows_.load(
                                                    std::memory_order_acquire);
  if (use_key_info_map_) {
    for (uint32_t i = 0; i < count; ++i) {
      const auto mapped = key_info_map_.find(keys[i]);
      if (mapped == key_info_map_.end()) return IndexError_NoExist;
      locations[i] = mapped->second;
    }
    key_lock.unlock();
  } else if (lookup_keys) {
    for (uint32_t i = 0; i < count; ++i) {
      const int ret = resolve_key_locked(keys[i], &locations[i]);
      if (ret != 0) return ret;
    }
  }

  std::array<IndexStorage::Segment::Pointer, kInlineBatch> inline_segments;
  ailego::BudgetedVector<IndexStorage::Segment::Pointer> overflow_segments;
  auto *segments = inline_segments.data();
  if (count > kInlineBatch) {
    overflow_segments.resize(count);
    segments = overflow_segments.data();
  }
  // A small, direct-mapped cache avoids repeated shared_ptr increments when
  // rows share a segment. Collisions only retain an extra owner (as before),
  // so lookup work and scratch stay bounded even for very large batches.
  constexpr size_t kOwnerSlots = 32;
  std::array<uint32_t, kOwnerSlots> cached_ids, cached_owners;
  uint32_t cached = 0;
  uint32_t owner_count = 0;
  {
    std::shared_lock<ailego::SharedMutex> read_lock(segments_mutex_);
    std::unique_lock<ailego::SharedMutex> write_lock(segments_mutex_,
                                                     std::defer_lock);
    for (uint32_t i = 0; i < count; ++i) {
      // Positional batches use only the segment directory. Resolve every
      // location and retain its segment under one lock, without entering the
      // key map or repeatedly locking locate_position() for each row.
      if (!lookup_keys && !locate_position_locked(keys[i], &locations[i]))
        return IndexError_NoExist;
      const size_t segment_index = locations[i].segment_id;
      if (segment_index >= segments_.size() && !write_lock.owns_lock()) {
        // No lock upgrade: append can run between unlock and lock. Retained
        // owners and existing locations stay valid in this append-only
        // directory; the fill loop rechecks its size under the write lock.
        read_lock.unlock();
        write_lock.lock();
      }
      for (size_t j = segments_.size(); j <= segment_index; ++j) {
        auto segment_id =
            ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, j);
        auto segment = storage_->get(segment_id);
        if (!segment) {
          LOG_ERROR("Failed to get segment %s", segment_id.c_str());
          return -1;
        }
        segments_.emplace_back(std::move(segment));
      }
      const size_t slot = segment_index & (kOwnerSlots - 1);
      const uint32_t mask = uint32_t{1} << slot;
      if (!(cached & mask) || cached_ids[slot] != segment_index) {
        cached_ids[slot] = static_cast<uint32_t>(segment_index);
        cached_owners[slot] = owner_count;
        segments[owner_count++] = segments_[segment_index];
        cached |= mask;
      }
      // Only the temporary location is remapped; persistent locations and
      // request order are unchanged. Every slot stays owned through reading.
      locations[i].segment_id = cached_owners[slot];
    }
  }

  IndexProvider::resize_blocks(blocks, count);
  IndexStorage::MemoryBlock arena;
  const size_t bytes = index_meta_.element_size();
  size_t stride = 0;
  if (scratch && count) {
    constexpr size_t alignment = AILEGO_CACHE_LINE_SIZE;
    if (!bytes || bytes > SIZE_MAX - (alignment - 1))
      return IndexError_NotImplemented;
    stride = ailego_align(bytes, alignment);
    if (count > SIZE_MAX / stride) return IndexError_NotImplemented;
    const size_t arena_bytes = count * stride;
    // An aligned arena may cost more than the old per-record representation
    // for odd lengths. Optional admission never prevents the old path trying.
    try {
      auto allocate = [&] {
        auto backing = std::allocate_shared<ailego::BudgetedAlignedBuffer>(
            ailego::BudgetedAllocator<ailego::BudgetedAlignedBuffer>{},
            arena_bytes, alignment);
        return IndexStorage::MemoryBlock::MakeSharedView(backing->data(),
                                                         backing);
      };
      arena = ailego::MemoryLimitPool::get_instance().capacity()
                  ? scratch->acquire(arena_bytes, alignment, true, allocate)
                  : allocate();
      arena.scratch_size_ = arena_bytes;
    } catch (const std::bad_alloc &) {
      return IndexError_NotImplemented;
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    const VectorLocation &loc = locations[i];
    const auto &segment = segments[loc.segment_id];
    size_t read = 0;
    if (segment && scratch) {
      auto snapshot = arena.share_scratch_slice(i * stride, bytes);
      read = segment->fetch(loc.offset, snapshot.data_, bytes);
      if (read == bytes) blocks[i] = std::move(snapshot);
    } else if (segment && !use_key_info_map_ && lookup_keys &&
               key_info_map_.find(keys[i]) != key_info_map_.end()) {
      auto snapshot = IndexStorage::MemoryBlock::AllocateOwned(bytes);
      read = segment->fetch(loc.offset, snapshot.data_, bytes);
      if (read == bytes) blocks[i] = std::move(snapshot);
    } else if (segment) {
      read = segment->read(loc.offset, blocks[i], bytes);
    }
    if (!segment || read != bytes) {
      LOG_ERROR("Failed to read segment, size=%u", index_meta_.element_size());
      return segment ? segment->read_error() : IndexError_ReadData;
    }
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::retain_stable_data(
    std::shared_ptr<const void> *lifetime) const {
  if (!lifetime) return IndexError_InvalidArgument;
  // MBT_MMAP also describes caller-managed scratch, so its tag alone cannot
  // establish that iterator data remains valid across reads.
  if (!storage_ || (storage_->name() != "MMapFileStorage" &&
                    storage_->name() != "MMapFileReadStorage")) {
    return IndexError_NotImplemented;
  }
  *lifetime = storage_;
  return 0;
}

IndexProvider::Iterator::Pointer FlatStreamerEntity::creater_iterator() const {
  // An external scan requires a request-bound source.
  if (use_external_vector_) return nullptr;
  // Iteration reads persisted blocks, never the per-key lookup tables.
  // Iteration callers preserve bad_alloc as NoMemory. Returning nullptr here
  // would turn a retryable budget refusal into an opaque runtime failure.
  auto entity = this->clone_impl(false, true);
  if (!entity) {
    LOG_ERROR("Failed to clone entity");
    return nullptr;
  }

  return Iterator::Pointer(new (std::nothrow)
                               FlatStreamerEntity::Iterator(std::move(entity)));
}

void FlatStreamerEntity::Iterator::read_next_block() {
  if (remaining_ == 0) {
    is_valid_ = false;
    return;
  }
  auto block_size = entity_->linear_block_size();
  while (segment_id_ < entity_->segments_.size()) {
    auto &segment = entity_->segments_[segment_id_];
    size_t off = block_index_ * block_size;
    if (off + block_size > segment->data_size()) {
      ++segment_id_;
      block_index_ = 0;
      continue;
    }
    BlockHeader header{};
    const BlockHeader *hd = &header;
    if (entity_->storage_->vec_buffer_pool()) {
      if (segment->fetch(off + block_size - sizeof(header), &header,
                         sizeof(header)) != sizeof(header)) {
        status_ = segment->read_error();
        break;
      }
    } else {
      block_.reset();
      if (segment->read(off, block_, block_size) != block_size) {
        LOG_ERROR("Failed to read block, off=%zu", off);
        status_ = segment->read_error();
        break;
      }
      data_ = block_.data();
      hd = reinterpret_cast<const BlockHeader *>(
          static_cast<const char *>(data_) + block_size - sizeof(BlockHeader));
    }
    if (hd->vector_count == 0) {
      ++block_index_;
      continue;
    }

    if (hd->vector_count > entity_->block_vector_count()) {
      status_ = IndexError_InvalidFormat;
      break;
    }
    block_vector_count_ = std::min<size_t>(hd->vector_count, remaining_);
    block_vector_index_ = 0;
    if (entity_->storage_->vec_buffer_pool()) {
      read_row();
      return;
    }
    size_t elemsize = entity_->index_meta_.element_size();
    keys_ = reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const char *>(data_) +
        elemsize * entity_->block_vector_count());
    return;
  }

  if (status_ == 0) status_ = IndexError_ReadData;
  is_valid_ = false;
}

void FlatStreamerEntity::Iterator::read_row() try {
  const size_t element_size = entity_->index_meta_.element_size();
  row_.resize(element_size);
  const auto &segment = entity_->segments_[segment_id_];
  const size_t offset = size_t{block_index_} * entity_->linear_block_size();
  const size_t key_offset = offset +
                            element_size * entity_->block_vector_count() +
                            size_t{block_vector_index_} * sizeof(key_);
  if (segment->fetch(offset + size_t{block_vector_index_} * element_size,
                     row_.data(), element_size) != element_size ||
      segment->fetch(key_offset, &key_, sizeof(key_)) != sizeof(key_)) {
    status_ = segment->read_error();
    is_valid_ = false;
  }
} catch (const std::bad_alloc &) {
  status_ = IndexError_NoMemory;
  is_valid_ = false;
}

int FlatStreamerEntity::init_storage(IndexStorage::Pointer storage) {
  meta_dirty_ = true;
  // Init Linear Meta Segment
  meta_.create_time = ailego::Realtime::Seconds();
  stats_.set_create_time(meta_.create_time);
  meta_.update_time = ailego::Realtime::Seconds();
  stats_.set_update_time(meta_.update_time);
  meta_.segment_count = 0;
  meta_.revision_id = 0;

  std::string str;
  index_meta_.serialize(&str);
  const size_t page = ailego::MemoryHelper::PageSize();

  meta_.header.header_size = sizeof(LinearIndexHeader) + str.size();
  meta_.header.total_vector_count = 0;
  meta_.header.linear_body_size = 0;
  meta_.header.block_count = 0;
  meta_.header.index_meta_size = str.size();
  meta_.header.linear_list_count = 1;

  adjust_segment_size(&meta_);

  LOG_DEBUG(
      "Create Streamer Index, VecSize=%u, BlockSize=%u SegmentSize=%u "
      "LinearListCount=%u",
      index_meta_.element_size(), meta_.header.block_size, meta_.segment_size,
      meta_.header.linear_list_count);

  size_t size = ailego_align(sizeof(meta_) + str.size(), page);
  int ret = storage->append(FLAT_LINEAR_META_SEG_ID, size);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to append segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return ret;
  }
  auto segment = storage->get(FLAT_LINEAR_META_SEG_ID);
  if (ailego_unlikely(!segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (segment->write(0, &meta_, sizeof(meta_)) != sizeof(meta_)) {
    LOG_ERROR("Failed to write segment data");
    return segment->write_error();
  }
  if (segment->write(sizeof(meta_), str.data(), str.size()) != str.size()) {
    LOG_ERROR("Failed to write segment data, size=%zu", str.size());
    return segment->write_error();
  }

  ret = storage->append("IndexMeta", str.size());
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to append segment IndexMeta, code: %d", ret);
    return ret;
  }
  auto index_meta_segment = storage->get("IndexMeta");
  if (index_meta_segment->write(0, str.data(), str.size()) != str.size()) {
    LOG_ERROR("Failed to write segment data, size=%zu", str.size());
    return index_meta_segment->write_error();
  }
  *stats_.mutable_index_size() += size;

  // Init Linear List Head Segment
  size = ailego_align(sizeof(BlockLocation) * linear_list_count(), page);
  ret = storage->append(FLAT_LINEAR_LIST_HEAD_SEG_ID, size);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to append segment %s for %s, size=%zu",
              FLAT_LINEAR_LIST_HEAD_SEG_ID.c_str(), IndexError::What(ret),
              size);
    return ret;
  }
  segment = storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID);
  if (ailego_unlikely(!segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_LIST_HEAD_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (segment->resize(size) != size) {
    LOG_ERROR("Failed to resize segment, size=%zu", size);
    return IndexError_WriteData;
  }
  segments_.emplace_back(std::move(segment));

  *stats_.mutable_index_size() += size;

  return 0;
}

int FlatStreamerEntity::load_linear_meta(IndexStorage::Pointer storage) {
  adjust_segment_size(&meta_);

  // Load Meta Segment
  auto segment = storage->get(FLAT_LINEAR_META_SEG_ID);
  if (!segment || segment->data_size() < sizeof(meta_)) {
    LOG_ERROR("Missing segment %s, or invalid segment size",
              FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_InvalidFormat;
  }
  IndexStorage::MemoryBlock data_block;
  if (segment->read(0, data_block, segment->data_size()) !=
      segment->data_size()) {
    LOG_ERROR("Failed to read storage, size=%zu", segment->data_size());
    check_read_budget(segment);
    return IndexError_InvalidFormat;
  }
  auto *mt = reinterpret_cast<const decltype(meta_) *>(data_block.data());
  if (mt->header.reserved_[0] != meta_.header.reserved_[0]) {
    LOG_ERROR("Unmatched Flat external-vector storage mode");
    return IndexError_Mismatch;
  }
  if (mt->header.block_vector_count != meta_.header.block_vector_count) {
    LOG_ERROR("Unmatched BlockVecCount Setting, Index %u vs Setting %u",
              mt->header.block_vector_count, meta_.header.block_vector_count);
    return IndexError_Mismatch;
  }
  if (mt->header.block_size != meta_.header.block_size) {
    LOG_ERROR("Unmatched BlockSize Setting, Index %u vs Setting %u",
              mt->header.block_size, meta_.header.block_size);
    return IndexError_Mismatch;
  }
  if (mt->header.index_meta_size + sizeof(meta_) > segment->data_size()) {
    LOG_ERROR("Invalid format, IndexMetaSize %u, SegmentSize %zu",
              mt->header.index_meta_size, segment->data_size());
    return IndexError_InvalidFormat;
  }
  if (mt->header.linear_list_count != meta_.header.linear_list_count) {
    LOG_ERROR("Unmatch LinearListCount, Index size %u vs Setting %u",
              mt->header.linear_list_count, meta_.header.linear_list_count);
    return IndexError_InvalidFormat;
  }
  IndexMeta index_meta;
  if (!index_meta.deserialize(mt->index_meta_data(),
                              mt->header.index_meta_size)) {
    LOG_ERROR("Failed to deserialize IndexMeta, size=%u",
              mt->header.index_meta_size);
    return IndexError_InvalidFormat;
  }
  if (!turbo::QuantizerStorageDataTypeMatches(index_meta, index_meta_)) {
    LOG_ERROR("Unmatched or invalid quantizer storage precision");
    return IndexError_Mismatch;
  }
  if (index_meta.data_type() != index_meta_.data_type() ||
      index_meta.dimension() != index_meta_.dimension() ||
      index_meta.element_size() != index_meta_.element_size() ||
      index_meta.metric_name() != index_meta_.metric_name() ||
      index_meta.quantizer_name() != index_meta_.quantizer_name()) {
    LOG_ERROR(
        "Unmatch IndexMeta, Index(type=%u dim=%u elemsize=%u metric=%s "
        "quantizer=%s) Setting(type=%u dim=%u elemsize=%u metric=%s "
        "quantizer=%s)",
        index_meta.data_type(), index_meta.dimension(),
        index_meta.element_size(), index_meta.metric_name().c_str(),
        index_meta.quantizer_name().c_str(), index_meta_.data_type(),
        index_meta_.dimension(), index_meta_.element_size(),
        index_meta_.metric_name().c_str(),
        index_meta_.quantizer_name().c_str());
    return IndexError_Mismatch;
  }
  // Segment Size can be reconfigurable
  auto segment_size = meta_.segment_size;
  std::memcpy(&meta_, mt, sizeof(meta_));
  meta_.segment_size = segment_size;
  return 0;
}

int FlatStreamerEntity::load_segment_keys_to_map(BlockLocation block) {
  while (this->is_valid_block(block)) {
    if (block.segment_id >= segments_.size()) return IndexError_InvalidFormat;
    const auto &segment = segments_[block.segment_id];
    if (!segment ||
        block.block_index >= segment->data_size() / linear_block_size())
      return IndexError_InvalidFormat;

    IndexStorage::MemoryBlock block_header_block;
    this->get_block_header(block, block_header_block);
    const auto *hd =
        static_cast<const BlockHeader *>(block_header_block.data());
    if (!hd) return segment->read_error();
    if (hd->vector_count > block_vector_count())
      return IndexError_InvalidFormat;
    IndexStorage::MemoryBlock keys_block;
    this->get_block_keys(block, keys_block);
    const auto *keys = static_cast<const uint64_t *>(keys_block.data());
    if (!keys) return segment->read_error();
    IndexStorage::MemoryBlock deletion_map_block;
    this->get_block_deletion_map(block, deletion_map_block);
    const auto *deletion_map =
        static_cast<const DeletionMap *>(deletion_map_block.data());
    if (!deletion_map) return segment->read_error();

    const uint64_t first_id =
        segment_first_id_[block.segment_id] +
        uint64_t{block.block_index} * block_vector_count();
    for (uint32_t i = 0; i < hd->vector_count; ++i) {
      const auto key = keys[i];
      if (!use_key_info_map_) {
        if (key == first_id + i && !deletion_map->test(i)) continue;
        has_nonpositional_rows_.store(true, std::memory_order_relaxed);
      }
      if (deletion_map->test(i) || key == kInvalidKey) continue;
      const VectorLocation loc(block.segment_id, false,
                               get_block_vector_offset(block.block_index, i));
      if (!use_key_info_map_) {
        key_info_map_.try_emplace(key, loc);
      } else {
        if (use_external_vector_ &&
            key_info_map_.find(key) == key_info_map_.end())
          external_keys_.push_back(key);
        key_info_map_[key] = loc;
      }
    }
    block = hd->next;
  }
  return 0;
}

bool FlatStreamerEntity::locate_position(uint64_t id, VectorLocation *loc,
                                         size_t *key_offset) const {
  std::shared_lock<ailego::SharedMutex> lock(segments_mutex_);
  return locate_position_locked(id, loc, key_offset);
}

bool FlatStreamerEntity::locate_position_locked(uint64_t id,
                                                VectorLocation *loc,
                                                size_t *key_offset) const {
  if (id >= vector_count()) return false;
  if (segment_first_id_.size() < 2) return false;
  auto upper = std::upper_bound(segment_first_id_.begin() + 1,
                                segment_first_id_.end(), id);
  const size_t segment_id = upper - segment_first_id_.begin() - 1;
  const uint64_t local = id - segment_first_id_[segment_id];
  const size_t block = local / block_vector_count();
  if (block >= segments_[segment_id]->data_size() / linear_block_size())
    return false;
  const uint32_t slot = local % block_vector_count();
  *loc =
      VectorLocation(segment_id, false, get_block_vector_offset(block, slot));
  if (key_offset) *key_offset = get_block_key_offset(block, slot);
  return true;
}

int FlatStreamerEntity::load_storage(IndexStorage::Pointer storage) {
  meta_dirty_ = false;
  int ret = this->load_linear_meta(storage);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  // Load Linear List
  auto hd_segment = storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID);
  if (ailego_unlikely(!hd_segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_LIST_HEAD_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (hd_segment->data_size() < linear_list_count() * sizeof(BlockLocation)) {
    LOG_ERROR("Invalid segment size, LinearListCount=%zu, size=%zu",
              linear_list_count(), hd_segment->data_size());
    return IndexError_InvalidFormat;
  }
  segments_.emplace_back(hd_segment);
  segment_first_id_.push_back(0);
  uint64_t first_id = 0;

  size_t index_size = hd_segment->capacity();
  for (size_t i = 1; i <= meta_.segment_count; ++i) {
    std::string segment_id =
        ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, i);
    auto seg = storage->get(segment_id);
    if (!seg || seg->data_size() % meta_.header.block_size != 0) {
      LOG_ERROR("Failed to get segment %s, or invalid segment size",
                segment_id.c_str());
      return IndexError_InvalidFormat;
    }
    index_size += seg->capacity();
    segment_first_id_.push_back(first_id);
    first_id += seg->data_size() / linear_block_size() * block_vector_count();
    segments_.emplace_back(std::move(seg));
  }

  for (size_t i = 0; i < linear_list_count(); i++) {
    IndexStorage::MemoryBlock head_block;
    this->get_head_block(head_block);
    const BlockLocation *bl =
        reinterpret_cast<const BlockLocation *>(head_block.data());
    if (ailego_unlikely(bl == nullptr)) {
      LOG_ERROR("Failed to get block loc");
      return IndexError_ReadData;
    }
    BlockLocation block = *bl;
    ret = this->load_segment_keys_to_map(block);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
  }

  char create_time[32];
  char update_time[32];
  ailego::Realtime::Gmtime(meta_.create_time, "%Y-%m-%d %H:%M:%S", create_time,
                           sizeof(create_time));
  ailego::Realtime::Gmtime(meta_.update_time, "%Y-%m-%d %H:%M:%S", update_time,
                           sizeof(update_time));
  LOG_DEBUG(
      "Load Index, IndexSize=%zu SegmentCount=%u SegmentSize=%u "
      "RevisionId=%zu BlockCount=%u BlockSize=%u "
      "BlockVectorCount=%u LinearListCount=%u TotalVecCount=%zu "
      "CreateTime=%s UpdateTime=%s",
      index_size, meta_.segment_count, meta_.segment_size,
      static_cast<size_t>(meta_.revision_id), meta_.header.block_count,
      meta_.header.block_size, meta_.header.block_vector_count,
      meta_.header.linear_list_count,
      static_cast<size_t>(meta_.header.total_vector_count), create_time,
      update_time);

  stats_.set_index_size(index_size);
  stats_.set_check_point(storage->check_point());
  stats_.set_create_time(meta_.create_time);
  stats_.set_revision_id(meta_.revision_id);
  stats_.set_update_time(meta_.update_time);
  stats_.set_loaded_count(meta_.header.total_vector_count);

  return 0;
}

int FlatStreamerEntity::alloc_segment() {
  // add()/add_vector_with_id() serialize allocation with mutex_. Keep the
  // cache lock out of storage allocation, which may wait for reader pins.
  size_t index;
  {
    std::lock_guard<ailego::SharedMutex> lock(segments_mutex_);
    index = segments_.size();
    if (index == segments_.capacity())
      segments_.reserve(std::max(size_t{8}, index * 2));
    if (index + 1 > segment_first_id_.capacity())
      segment_first_id_.reserve(std::max(size_t{8}, (index + 1) * 2));
  }
  if (index == kMaxSegmentId) {
    LOG_ERROR("Failed to alloc new segment, exceed max count %zu",
              kMaxSegmentId);
    return IndexError_IndexFull;
  }

  std::string segment_id =
      ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, index);
  size_t size =
      ailego_align(meta_.segment_size, ailego::MemoryHelper::PageSize());
  auto segment = storage_->get(segment_id);
  if (segment) {
    if (segment->padding_size() < linear_block_size()) {
      LOG_ERROR(
          "Unexpect segment, index=%zu, data_size=%zu "
          "padding_size=%zu block_size=%zu",
          index, segment->data_size(), segment->padding_size(),
          linear_block_size());
      return IndexError_Runtime;
    }
    LOG_WARN("Alloc an existing segment=%s capacity=%zu", segment_id.c_str(),
             segment->capacity());
  } else {
    int ret = storage_->append(segment_id, size);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to alloc segment from storage");
      return ret;
    }
    segment = storage_->get(segment_id);
    if (ailego_unlikely(!segment)) {
      LOG_ERROR("Failed to get segment %s", segment_id.c_str());
      return IndexError_Runtime;
    }
  }
  auto next_meta = meta_;
  next_meta.segment_count += 1;
  next_meta.header.linear_body_size += size;
  auto meta_segment = storage_->get(FLAT_LINEAR_META_SEG_ID);
  if (!meta_segment) return IndexError_Runtime;
  IndexStorage::SegmentData meta_write{0, sizeof(next_meta), &next_meta};
  if (!meta_segment->write_batch(&meta_write, 1))
    return meta_segment->write_error();
  // All allocations precede the persisted publication; reserved insertions
  // cannot reject the new directory after the metadata has been written.
  {
    std::lock_guard<ailego::SharedMutex> lock(segments_mutex_);
    if (segment_first_id_.empty()) segment_first_id_.push_back(0);
    const uint64_t first_id =
        index == 1 ? 0
                   : segment_first_id_.back() + segments_.back()->data_size() /
                                                    linear_block_size() *
                                                    block_vector_count();
    segment_first_id_.push_back(first_id);
    segments_.emplace_back(std::move(segment));
  }
  meta_ = next_meta;
  *stats_.mutable_index_size() += size;

  return 0;
}

int FlatStreamerEntity::alloc_block(const BlockLocation &next,
                                    BlockLocation *block) {
  IndexStorage::Segment::Pointer segment;
  size_t segment_id;
  {
    std::shared_lock<ailego::SharedMutex> lock(segments_mutex_);
    segment_id = segments_.size() - 1;
    segment = segments_.back();
  }
  if (segment_id == 0 || segment->padding_size() < linear_block_size()) {
    int ret = this->alloc_segment();
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
    std::shared_lock<ailego::SharedMutex> lock(segments_mutex_);
    segment_id = segments_.size() - 1;
    segment = segments_.back();
  }

  size_t block_index = segment->data_size() / linear_block_size();
  if (block_index == kMaxBlockId) {
    LOG_ERROR("Failed to alloc block, exceed max count %zu per segment",
              kMaxBlockId);
    return IndexError_IndexFull;
  }

  BlockHeader header;
  header.next = next;
  header.vector_count = 0;
  header.column_major = false;

  const size_t old_size = segment->data_size();
  const size_t hd_off = old_size + linear_block_size() - sizeof(header);
  const size_t del_off = hd_off - sizeof(DeletionMap);
  DeletionMap reset_del_map{};
  const IndexStorage::SegmentData writes[] = {
      {del_off, sizeof(reset_del_map), &reset_del_map},
      {hd_off, sizeof(header), &header}};
  if (!segment->write_batch(writes, 2)) return segment->write_error();
  BlockLocation published;
  published.segment_id = segment_id;
  published.block_index = block_index;
  int ret = update_head_block(published);
  if (ret != 0) {
    segment->resize(old_size);
    return ret;
  }
  ++meta_.header.block_count;
  *block = published;

  return 0;
}

class FlatStreamerEntity::PreparedVectorAdd final
    : public IndexStreamer::PreparedAdd {
 public:
  PreparedVectorAdd(FlatStreamerEntity &entity,
                    std::unique_lock<std::mutex> lock,
                    IndexStorage::Segment::Pointer segment,
                    std::unique_ptr<IndexStorage::Segment::PreparedWrite> write,
                    uint64_t key, VectorLocation location,
                    KeyMap::node_type pending_key)
      : entity_(entity),
        lock_(std::move(lock)),
        segment_(std::move(segment)),
        write_(std::move(write)),
        key_(key),
        location_(location),
        pending_key_(std::move(pending_key)) {}

  void commit() noexcept override {
    if (!write_) return;
    write_->commit();
    entity_.publish_key(key_, location_, std::move(pending_key_),
                        entity_.vector_count());
    ++entity_.meta_.header.total_vector_count;
    ++*entity_.stats_.mutable_added_count();
    entity_.stats_.set_revision_id(entity_.meta_.revision_id + 1);
    write_.reset();
    lock_.unlock();
  }

 private:
  FlatStreamerEntity &entity_;
  std::unique_lock<std::mutex> lock_;
  IndexStorage::Segment::Pointer segment_;
  std::unique_ptr<IndexStorage::Segment::PreparedWrite> write_;
  uint64_t key_;
  VectorLocation location_;
  KeyMap::node_type pending_key_;
};

int FlatStreamerEntity::add_to_block(
    const BlockLocation &block, uint64_t key, const void *data, size_t size,
    std::unique_lock<std::mutex> *lock,
    std::unique_ptr<IndexStreamer::PreparedAdd> *out) {
  const auto segment = get_segment(block.segment_id);
  const size_t hd_off = get_block_header_offset(block.block_index);
  BlockHeader hd;
  const int header_status = FetchInsertHeader(segment, hd_off, hd);
  if (header_status != 0) return header_status;

  if (hd.vector_count == block_vector_count()) {
    return IndexError_IndexFull;
  }

  const auto ordinal = vector_count();
  auto pending_key = prepare_key(key, ordinal);
  const size_t vector_off =
      get_block_vector_offset(block.block_index, hd.vector_count);
  const size_t key_off =
      get_block_key_offset(block.block_index, hd.vector_count);
  ++hd.vector_count;
  const IndexStorage::SegmentData writes[] = {{vector_off, size, data},
                                              {key_off, sizeof(key), &key},
                                              {hd_off, sizeof(hd), &hd}};
  VectorLocation loc(block.segment_id, false, vector_off);
  if (out) {
    std::unique_ptr<IndexStorage::Segment::PreparedWrite> prepared;
    const int ret = segment->prepare_write_batch(writes, 3, &prepared);
    if (ret != 0) return ret;
    *out = std::make_unique<PreparedVectorAdd>(
        *this, std::move(*lock), std::move(segment), std::move(prepared), key,
        loc, std::move(pending_key));
    return 0;
  }
  // External vectors belong to the source. Persist only IDs and the header;
  // internal vectors keep the atomic batched write including their payload.
  if (!segment->write_batch(writes + (use_external_vector_ ? 1 : 0),
                            use_external_vector_ ? 2 : 3))
    return segment->write_error();

  publish_key(key, loc, std::move(pending_key), ordinal);

  ++meta_.header.total_vector_count;
  return 0;
}

int FlatStreamerEntity::append_vector_with_id(
    uint32_t id, const void *query, uint32_t size,
    std::unique_lock<std::mutex> &lock,
    std::unique_ptr<IndexStreamer::PreparedAdd> *out) {
  BlockLocation block;
  const int head_status = FetchInsertHeader(get_segment(0), 0, block);
  if (head_status != 0) return head_status;
  if (!is_valid_block(block)) {
    const int ret = alloc_block(block, &block);
    if (ret != 0) return ret;
  }
  ailego::BudgetedVector<char> empty_vector;
  if (vector_count() < id) empty_vector.resize(size);
  while (vector_count() < id) {
    // The omitted vectors belong to earlier, already committed documents.
    int ret = add_to_block(block, kInvalidKey, empty_vector.data(), size);
    if (ret == IndexError_IndexFull) {
      ret = alloc_block(block, &block);
      if (ret == 0)
        ret = add_to_block(block, kInvalidKey, empty_vector.data(), size);
    }
    if (ret != 0) return ret;
  }

  int ret = add_to_block(block, id, query, size, &lock, out);
  if (ret == IndexError_IndexFull) {
    ret = alloc_block(block, &block);
    if (ret == 0) ret = add_to_block(block, id, query, size, &lock, out);
  }
  return ret;
}

int FlatStreamerEntity::prepare_add_vector_with_id(
    uint32_t id, const void *query, uint32_t size,
    std::unique_ptr<IndexStreamer::PreparedAdd> *out) try {
  if (!query || !out || *out || use_external_vector_ ||
      size != index_meta_.element_size())
    return IndexError_InvalidArgument;
  std::unique_lock<std::mutex> lock(mutex_);
  if (id < vector_count()) return IndexError_Duplicate;
  if (!use_key_info_map_ &&
      has_nonpositional_rows_.load(std::memory_order_acquire) &&
      contains_key(id))
    return IndexError_Duplicate;
  meta_dirty_ = true;
  return append_vector_with_id(id, query, size, lock, out);
} catch (const ReadError &error) {
  return error.status;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::add_vector_with_id(const uint32_t id, const void *query,
                                           const uint32_t size) try {
  if (use_external_vector_) {
    // Keep sparse external IDs compact. Updates belong to the source.
    int ret = add(id, query, size);
    return ret == IndexError_Duplicate ? 0 : ret;
  }
  std::unique_lock<std::mutex> lock(mutex_);

  if (size != static_cast<size_t>(index_meta_.element_size())) {
    LOG_ERROR("Failed to add, mismatch size %u vs elemsize %u", size,
              index_meta_.element_size());
    return IndexError_Mismatch;
  }


  if (!use_key_info_map_ &&
      has_nonpositional_rows_.load(std::memory_order_acquire) &&
      contains_key(id))
    return IndexError_Duplicate;
  meta_dirty_ = true;
  if (id >= vector_count()) {
    const int ret = append_vector_with_id(id, query, size, lock, nullptr);
    if (ret != 0) return ret;
  } else {
    VectorLocation vector_loc{};
    size_t key_off = 0;
    if (!locate_position(id, &vector_loc, &key_off)) return IndexError_ReadData;
    auto segment = this->get_segment(vector_loc.segment_id);
    if (!segment) return IndexError_WriteData;
    uint64_t old_key = kInvalidKey;
    std::unique_lock<ailego::SharedMutex> key_lock(*key_info_map_lock_,
                                                   std::defer_lock);
    if (!use_key_info_map_ &&
        has_nonpositional_rows_.load(std::memory_order_acquire)) {
      key_lock.lock();
      if (segment->fetch(key_off, &old_key, sizeof(old_key)) != sizeof(old_key))
        return segment->read_error();
    }
    auto pending_key = prepare_key(id, id);
    size_t vector_off = vector_loc.offset;
    const uint64_t key = id;
    const IndexStorage::SegmentData writes[] = {{vector_off, size, query},
                                                {key_off, sizeof(key), &key}};
    if (!segment->write_batch(writes, 2)) return segment->write_error();
    if (key_lock.owns_lock() && old_key != kInvalidKey && old_key != key) {
      auto it = key_info_map_.find(old_key);
      if (it != key_info_map_.end() && it->second == vector_loc)
        key_info_map_.erase(it);
    }
    publish_key(key, vector_loc, std::move(pending_key), id);
  }
  (*stats_.mutable_added_count())++;
  stats_.set_revision_id(meta_.revision_id + 1);

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

}  // namespace core
}  // namespace zvec
