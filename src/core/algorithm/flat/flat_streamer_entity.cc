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
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <numeric>
#include <shared_mutex>
#include <ailego/pattern/scope_guard.h>
#include <zvec/core/framework/index_error.h>
#include "utility/legacy_read_buffer.h"
#include "utility/staged_write_segment.h"
#include "utility/streamer_key_mode.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

namespace {
bool IsMappedFileStorage(const IndexStorage &storage) {
  return storage.name() == "MMapFileStorage" ||
         storage.name() == "MMapFileReadStorage";
}

template <typename Header>
int FetchFlatHeader(const IndexStorage::Segment::Pointer &segment,
                    size_t offset, Header &header) {
  if (!segment) return IndexError_ReadData;
  if (segment->fetch(offset, &header, sizeof(header)) == sizeof(header)) {
    return 0;
  }
  return segment->read_error();
}

ailego_force_inline int ReadFlatVector(IndexStorage::Segment &segment,
                                       size_t offset, size_t bytes,
                                       IndexStorage::MemoryBlock &out) {
  if (segment.read(offset, out, bytes) != bytes) {
    const int status = segment.read_error();
    out.reset();
    return status;
  }
  return 0;
}

int WriteZeroVector(IndexStorage::Segment &segment, size_t offset,
                    size_t size) {
  static constexpr std::array<uint8_t, 4096> kZeroChunk{};
  for (size_t off = 0; off < size;) {
    const size_t chunk = std::min(kZeroChunk.size(), size - off);
    if (segment.write(offset + off, kZeroChunk.data(), chunk) != chunk) {
      return segment.write_error();
    }
    off += chunk;
  }
  return 0;
}

// A search may add to a caller-owned heap. Bound the new selection using its
// current worst score, then merge only the winners through the existing heap.
void ResetBatchTopK(turbo::BatchTopK *topk, const IndexDocumentHeap &heap) {
  float bound = heap.threshold();
  bool strict = false;
  if (heap.full() && heap.front().score() <= bound) {
    bound = heap.front().score();
    strict = true;
  }
  topk->reset(heap.limit(), bound, strict);
}

void MergeBatchTopK(turbo::BatchTopK *topk, IndexDocumentHeap *heap) {
  topk->finish();
  for (size_t i = 0; i < topk->size(); ++i) {
    const auto candidate = topk->result(i);
    heap->emplace(candidate.id, candidate.score, kInvalidNodeId);
  }
}
}  // namespace

int FlatContiguousStreamerEntity::evaluate_distances(
    const ContiguousStorage &storage, const void *query,
    const std::vector<uint64_t> *p_keys, const IndexFilter &filter,
    size_t batch_size, FlatSearchScratch *scratch,
    IndexContext::Stats *context_stats, IndexDocumentHeap *heap) const {
  if (!storage.vector_memory || !query || !scratch || batch_size == 0 ||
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
  const size_t candidate_count =
      p_keys ? p_keys->size() : storage.vector_count - storage.deleted_count;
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
    } else if (p_keys) {
      for (size_t i = 0; i < vector_ptrs.size(); ++i) {
        heap->emplace(vector_keys[i], distances[i], kInvalidNodeId);
      }
    } else {
      for (size_t i = 0; i < vector_ptrs.size(); ++i) {
        const auto pos = static_cast<node_id_t>(vector_keys[i]);
        const uint64_t key = storage.position_to_key.empty()
                                 ? pos
                                 : storage.position_to_key[pos];
        heap->emplace(key, distances[i], pos);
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
      const void *vector = get_vector_ptr_by_key(storage, key);
      if (vector && (!filter.is_valid() || !filter(key))) append(key, vector);
    }
  } else {
    for (size_t position = 0; position < storage.vector_count; ++position) {
      if (storage.is_deleted(position)) {
        if (context_stats) ++(*context_stats->mutable_filtered_count());
        continue;
      }
      const uint64_t vector_key = storage.position_to_key.empty()
                                      ? position
                                      : storage.position_to_key[position];
      // Reject invalid keys before the user filter and count each rejection.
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
      append(position, vector);
    }
  }
  evaluate_batch();
  if (use_topk) {
    if (p_keys) {
      MergeBatchTopK(&topk, heap);
    } else {
      topk.finish();
      for (size_t i = 0; i < topk.size(); ++i) {
        const auto candidate = topk.result(i);
        const auto pos = static_cast<node_id_t>(candidate.id);
        const uint64_t key = storage.position_to_key.empty()
                                 ? pos
                                 : storage.position_to_key[pos];
        heap->emplace(key, candidate.score, pos);
      }
    }
  }
  return 0;
}

FlatStreamerEntity::FlatStreamerEntity(IndexStreamer::Stats &stats)
    : stats_(stats) {}

void FlatStreamerEntity::ActiveOverwriteRead::unregister() {
  if (!state) return;
  std::lock_guard<std::mutex> lock(state->mutex);
  if (prev) {
    prev->next = next;
  } else if (state->head == this) {
    state->head = next;
  }
  if (next) next->prev = prev;
  prev = nullptr;
  next = nullptr;
  state = nullptr;
}

bool FlatStreamerEntity::ActiveOverwriteRead::is_current() const {
  if (!state) return !conflicted;
  std::lock_guard<std::mutex> lock(state->mutex);
  return !conflicted;
}

bool FlatStreamerEntity::ActiveOverwriteRead::slot_is_current(
    uint32_t slot) const {
  if (!state) return !conflicted;
  std::lock_guard<std::mutex> lock(state->mutex);
  if (slot < single.slot || slot - single.slot >= 32) return false;
  if ((conflicted_slots & (uint32_t{1} << (slot - single.slot))) != 0) {
    return false;
  }
  return !(state->active_overwrite &&
           state->active_segment_id == single.segment_id &&
           state->active_block_index == single.block_index &&
           state->active_slot == slot);
}

bool FlatStreamerEntity::ActiveOverwriteRead::slot_key_is_current(
    uint32_t slot) const {
  if (!state) return !conflicted;
  std::lock_guard<std::mutex> lock(state->mutex);
  if (slot < single.slot || slot - single.slot >= 32) return false;
  if ((key_changed_slots & (uint32_t{1} << (slot - single.slot))) != 0) {
    return false;
  }
  return !(state->active_overwrite &&
           state->active_segment_id == single.segment_id &&
           state->active_block_index == single.block_index &&
           state->active_slot == slot &&
           state->active_old_key != state->active_new_key);
}

uint32_t FlatStreamerEntity::ActiveOverwriteRead::clean_window_end(
    uint32_t start_slot, uint32_t max_end_slot) const {
  if (!state) return conflicted ? start_slot : max_end_slot;
  std::lock_guard<std::mutex> lock(state->mutex);
  uint32_t end = start_slot;
  while (end < max_end_slot) {
    if (end < single.slot || end - single.slot >= 32) break;
    if ((conflicted_slots & (uint32_t{1} << (end - single.slot))) != 0) break;
    if (state->active_overwrite &&
        state->active_segment_id == single.segment_id &&
        state->active_block_index == single.block_index &&
        state->active_slot == end) {
      break;
    }
    ++end;
  }
  return end;
}

void FlatStreamerEntity::decode_location(const VectorLocation &location,
                                         uint32_t *block_index,
                                         uint32_t *slot) const {
  const size_t block_size = linear_block_size();
  const size_t stride = stored_vector_size();
  *block_index =
      block_size ? static_cast<uint32_t>(location.offset / block_size) : 0;
  *slot = block_size && stride
              ? static_cast<uint32_t>((location.offset % block_size) / stride)
              : 0;
}

bool FlatStreamerEntity::begin_row_overwrite_read(
    const VectorLocation &location, ActiveOverwriteRead *guard) const {
  guard->unregister();
  guard->conflicted = false;
  if (!overwrite_state_) return true;
  uint32_t block_index = 0;
  uint32_t slot = 0;
  decode_location(location, &block_index, &slot);
  guard->single = {location.segment_id, block_index, slot};
  guard->batch = nullptr;
  guard->batch_count = 0;
  guard->check_slot = true;
  guard->is_key_batch = false;
  guard->conflicted_slots = 0;
  std::lock_guard<std::mutex> lock(overwrite_state_->mutex);
  if (overwrite_state_->active_overwrite &&
      guard->matches(overwrite_state_->active_segment_id,
                     overwrite_state_->active_block_index,
                     overwrite_state_->active_slot)) {
    guard->conflicted = true;
    return false;
  }
  guard->state = overwrite_state_.get();
  guard->prev = nullptr;
  guard->next = overwrite_state_->head;
  if (overwrite_state_->head) overwrite_state_->head->prev = guard;
  overwrite_state_->head = guard;
  return true;
}

bool FlatStreamerEntity::begin_batch_overwrite_read(
    const ActiveOverwriteRead::RowKey *rows, size_t count,
    ActiveOverwriteRead *guard) const {
  guard->unregister();
  guard->conflicted = false;
  if (!overwrite_state_ || count == 0) return true;
  guard->batch = rows;
  guard->batch_count = count;
  guard->check_slot = true;
  guard->is_key_batch = false;
  guard->conflicted_slots = 0;
  std::lock_guard<std::mutex> lock(overwrite_state_->mutex);
  if (overwrite_state_->active_overwrite &&
      guard->matches(overwrite_state_->active_segment_id,
                     overwrite_state_->active_block_index,
                     overwrite_state_->active_slot)) {
    guard->conflicted = true;
    return false;
  }
  guard->state = overwrite_state_.get();
  guard->prev = nullptr;
  guard->next = overwrite_state_->head;
  if (overwrite_state_->head) overwrite_state_->head->prev = guard;
  overwrite_state_->head = guard;
  return true;
}

bool FlatStreamerEntity::begin_block_overwrite_read(
    uint32_t segment_id, uint32_t block_index,
    ActiveOverwriteRead *guard) const {
  guard->unregister();
  guard->conflicted = false;
  if (!overwrite_state_) return true;
  guard->single = {segment_id, block_index, 0};
  guard->batch = nullptr;
  guard->batch_count = 0;
  guard->check_slot = false;
  guard->is_key_batch = false;
  guard->conflicted_slots = 0;
  std::lock_guard<std::mutex> lock(overwrite_state_->mutex);
  if (overwrite_state_->active_overwrite &&
      guard->matches(overwrite_state_->active_segment_id,
                     overwrite_state_->active_block_index,
                     overwrite_state_->active_slot)) {
    guard->conflicted = true;
    return false;
  }
  guard->state = overwrite_state_.get();
  guard->prev = nullptr;
  guard->next = overwrite_state_->head;
  if (overwrite_state_->head) overwrite_state_->head->prev = guard;
  overwrite_state_->head = guard;
  return true;
}

bool FlatStreamerEntity::begin_key_batch_overwrite_read(
    uint32_t segment_id, uint32_t block_index, uint32_t batch_first,
    uint32_t current_slot, ActiveOverwriteRead *guard) const {
  guard->unregister();
  guard->conflicted = false;
  guard->conflicted_slots = 0;
  guard->key_changed_slots = 0;
  guard->changed_old_key = kInvalidKey;
  guard->changed_new_key = kInvalidKey;
  guard->changed_count = 0;
  if (!overwrite_state_) return true;
  guard->single = {segment_id, block_index, batch_first};
  guard->batch = nullptr;
  guard->batch_count = 0;
  guard->is_key_batch = true;
  std::lock_guard<std::mutex> lock(overwrite_state_->mutex);
  if (overwrite_state_->active_overwrite &&
      overwrite_state_->active_segment_id == segment_id &&
      overwrite_state_->active_block_index == block_index) {
    if (overwrite_state_->active_slot == current_slot &&
        overwrite_state_->active_old_key != overwrite_state_->active_new_key) {
      guard->conflicted = true;
      return false;
    }
    guard->mark_overwrite(
        segment_id, block_index, overwrite_state_->active_slot,
        overwrite_state_->active_old_key, overwrite_state_->active_new_key);
  }
  guard->state = overwrite_state_.get();
  guard->prev = nullptr;
  guard->next = overwrite_state_->head;
  if (overwrite_state_->head) overwrite_state_->head->prev = guard;
  overwrite_state_->head = guard;
  return true;
}

void FlatStreamerEntity::begin_block_slots_read(
    uint32_t segment_id, uint32_t block_index,
    ActiveOverwriteRead *guard) const {
  guard->unregister();
  guard->conflicted = false;
  guard->conflicted_slots = 0;
  guard->key_changed_slots = 0;
  guard->changed_old_key = kInvalidKey;
  guard->changed_new_key = kInvalidKey;
  guard->changed_count = 0;
  if (!overwrite_state_) return;
  guard->single = {segment_id, block_index, 0};
  guard->batch = nullptr;
  guard->batch_count = 0;
  guard->is_key_batch = true;
  std::lock_guard<std::mutex> lock(overwrite_state_->mutex);
  if (overwrite_state_->active_overwrite) {
    guard->mark_overwrite(
        overwrite_state_->active_segment_id,
        overwrite_state_->active_block_index, overwrite_state_->active_slot,
        overwrite_state_->active_old_key, overwrite_state_->active_new_key);
  }
  guard->state = overwrite_state_.get();
  guard->prev = nullptr;
  guard->next = overwrite_state_->head;
  if (overwrite_state_->head) overwrite_state_->head->prev = guard;
  overwrite_state_->head = guard;
}

void FlatStreamerEntity::end_block_slots_read(ActiveOverwriteRead *guard,
                                              BlockOverwriteInfo *info) const {
  *info = {};
  if (!guard->state) return;
  std::lock_guard<std::mutex> lock(guard->state->mutex);
  info->conflicted_slots = guard->conflicted_slots;
  info->key_changed_slots = guard->key_changed_slots;
  info->changed_old_key = guard->changed_old_key;
  info->changed_new_key = guard->changed_new_key;
  info->changed_count = guard->changed_count;
  if (guard->prev) {
    guard->prev->next = guard->next;
  } else if (guard->state->head == guard) {
    guard->state->head = guard->next;
  }
  if (guard->next) guard->next->prev = guard->prev;
  guard->prev = nullptr;
  guard->next = nullptr;
  guard->state = nullptr;
}

bool FlatStreamerEntity::end_overwrite_read(ActiveOverwriteRead *guard) const {
  if (!guard->state) return !guard->conflicted;
  std::lock_guard<std::mutex> lock(guard->state->mutex);
  const bool ok = !guard->conflicted;
  if (guard->prev) {
    guard->prev->next = guard->next;
  } else if (guard->state->head == guard) {
    guard->state->head = guard->next;
  }
  if (guard->next) guard->next->prev = guard->prev;
  guard->prev = nullptr;
  guard->next = nullptr;
  guard->state = nullptr;
  return ok;
}

int FlatStreamerEntity::open(IndexStorage::Pointer storage,
                             const IndexMeta & /*mt*/) try {
  if (storage_) {
    LOG_ERROR("An storage instance is already opened");
    return IndexError_Duplicate;
  }
  // segments_[0] store the meta information of the linear list
  ailego_assert_with(segments_.size() == 0, "Invalid Size");

  const auto pool = storage->vec_buffer_pool();
  use_pool_budget_ = pool != nullptr;
  bool opened = false;
  const auto cleanup_on_failure = ailego::ScopeGuard::Make([&] {
    if (opened) return;
    decltype(segments_)(
        ailego::ConditionalBudgetedAllocator<IndexStorage::Segment::Pointer>(
            false))
        .swap(segments_);
    decltype(segment_first_id_)(
        ailego::ConditionalBudgetedAllocator<uint64_t>(false))
        .swap(segment_first_id_);
    decltype(id_key_vector_)(
        ailego::ConditionalBudgetedAllocator<uint64_t>(false))
        .swap(id_key_vector_);
    iterator_lifetime_.reset();
    published_count_.store(0, std::memory_order_release);
    live_vector_count_.store(0, std::memory_order_relaxed);
    has_non_positional_rows_ = false;
    overwrite_state_.reset();
    key_info_map_.reset();
    scratch_key_map_.reset();
    non_positional_key_counts_.set_budgeted(false);
    non_positional_keys_ready_ = false;
    use_pool_budget_ = false;
  });
  decltype(segments_)(
      ailego::ConditionalBudgetedAllocator<IndexStorage::Segment::Pointer>(
          use_pool_budget_))
      .swap(segments_);
  decltype(segment_first_id_)(
      ailego::ConditionalBudgetedAllocator<uint64_t>(use_pool_budget_))
      .swap(segment_first_id_);
  decltype(id_key_vector_)(
      ailego::ConditionalBudgetedAllocator<uint64_t>(use_pool_budget_))
      .swap(id_key_vector_);
  non_positional_key_counts_.set_budgeted(use_pool_budget_);

  if (pool && pool->writable()) {
    overwrite_state_ = std::allocate_shared<OverwriteState>(
        ailego::BudgetedAllocator<OverwriteState>{});
  }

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

  const bool is_writable_storage = (!pool || pool->writable()) &&
                                   storage->name() != "MMapFileReadStorage" &&
                                   storage->name() != "FileReadStorage" &&
                                   storage->name() != "MemoryReadStorage" &&
                                   storage->name() != "BufferReadStorage";
  if (use_key_info_map_ && is_writable_storage) {
    scratch_key_map_.emplace(0, std::hash<uint64_t>{},
                             std::equal_to<uint64_t>{},
                             KeyMapAllocator(use_pool_budget_));
    scratch_key_map_->reserve(1);
  }

  published_count_.store(meta_.header.total_vector_count,
                         std::memory_order_release);
  if (!use_key_info_map_) {
    const int status = rebuild_live_count();
    if (status != 0) return status;
  }
  iterator_lifetime_ = std::make_shared<const uint8_t>(0);
  storage_ = storage;
  opened = true;
  LOG_DEBUG("Open storage %s done, metric=%s", storage_->name().c_str(),
            index_meta_.metric_name().c_str());

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  iterator_lifetime_.reset();
  published_count_.store(0, std::memory_order_release);
  live_vector_count_.store(0, std::memory_order_relaxed);
  has_non_positional_rows_ = false;
  decltype(segments_)(
      ailego::ConditionalBudgetedAllocator<IndexStorage::Segment::Pointer>(
          false))
      .swap(segments_);
  decltype(segment_first_id_)(
      ailego::ConditionalBudgetedAllocator<uint64_t>(false))
      .swap(segment_first_id_);
  storage_.reset();
  overwrite_state_.reset();
  key_info_map_.reset();
  scratch_key_map_.reset();
  non_positional_key_counts_.set_budgeted(false);
  non_positional_keys_ready_ = false;
  decltype(id_key_vector_)(
      ailego::ConditionalBudgetedAllocator<uint64_t>(false))
      .swap(id_key_vector_);
  use_pool_budget_ = false;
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
  const bool valid_size =
      size == static_cast<size_t>(index_meta_.element_size());
  size_t prepared_non_positional_slot = NonPositionalKeyTable::kNoSlot;
  if (filter_same_key_) {
    bool duplicate = false;
    const bool prepare_non_positional = valid_size && !use_key_info_map_ &&
                                        key != kInvalidKey &&
                                        key != meta_.header.total_vector_count;
    const int dup_status = check_live_key_and_prepare(
        key, prepare_non_positional, &duplicate, &prepared_non_positional_slot);
    if (dup_status != 0) return dup_status;
    if (duplicate) {
      LOG_WARN("Try to add duplicate key, drop it");
      return IndexError_Duplicate;
    }
  }
  if (!valid_size) {
    LOG_ERROR("Failed to add, mismatch size %zu vs elemsize %u", size,
              index_meta_.element_size());
    return IndexError_Mismatch;
  }

  size_t next_live_count = live_vector_count_.load(std::memory_order_relaxed);
  const size_t position = vector_count();
  if (!use_key_info_map_ && key != kInvalidKey) {
    if (key == position) {
      size_t superseded = 0;
      if (has_non_positional_rows_) {
        const int status = count_live_key(key, &superseded);
        if (status != 0) return status;
      }
      next_live_count = next_live_count - superseded + 1;
    } else {
      bool superseded = false;
      const int status =
          is_superseded_non_positional_row(position, key, &superseded);
      if (status != 0) return status;
      if (!superseded) ++next_live_count;
    }
  }

  BlockLocation block;
  const int head_status = FetchFlatHeader(get_segment(0), 0, block);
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

  if (prepared_non_positional_slot != NonPositionalKeyTable::kNoSlot) {
    non_positional_key_counts_.commit_prepared(prepared_non_positional_slot,
                                               key);
  }

  if (!use_key_info_map_) {
    has_non_positional_rows_ |= key != kInvalidKey && key != position;
    live_vector_count_.store(next_live_count, std::memory_order_release);
  }
  (*stats_.mutable_added_count())++;
  stats_.set_revision_id(meta_.revision_id + 1);

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::search(const void *query, const IndexFilter &filter,
                               uint32_t *scan_count, IndexDocumentHeap *heap,
                               IndexContext::Stats *context_stats,
                               FlatSearchScratch *scratch, size_t batch_size,
                               bool track_positions) const {
  if (use_external_vector_) return IndexError_Unsupported;
  // Appends link new blocks at the head and write the block header before
  // publishing the row count. Start at the last published row so a newer
  // head cannot enter this scan, and cap the visible rows in its block.
  ScanSnapshot snapshot{vector_count()};
  if (snapshot.published == 0) return 0;
  if (block_vector_count() == 0) return IndexError_InvalidFormat;
  VectorLocation last;
  if (!locate_position(snapshot.published - 1, &last, nullptr,
                       &snapshot.head.block_index, &snapshot.last_slot)) {
    return IndexError_ReadData;
  }
  snapshot.head.segment_id = last.segment_id;
  if ((quantizer_ || batch_distance_) &&
      index_meta_.major_order() == IndexMeta::MO_ROW &&
      heap->limit() < snapshot.published) {
    if (scratch) {
      return search_batch_rows(query, filter, scan_count, heap, context_stats,
                               scratch, batch_size, snapshot, track_positions);
    }
    FlatSearchScratch local_scratch;
    return search_batch_rows(query, filter, scan_count, heap, context_stats,
                             &local_scratch, batch_size, snapshot,
                             track_positions);
  }

  BlockLocation block = snapshot.head;
  while (this->is_valid_block(block)) {
    const auto segment = get_segment(block.segment_id);
    BlockHeader hd{};
    const int hd_status = FetchFlatHeader(
        segment, get_block_header_offset(block.block_index), hd);
    if (ailego_unlikely(hd_status != 0)) {
      LOG_ERROR("Failed to get block header");
      return hd_status;
    }
    if (ailego_unlikely(hd.vector_count > block_vector_count())) {
      LOG_ERROR("Invalid block vector_count=%u exceeds block_vector_count=%zu",
                hd.vector_count, block_vector_count());
      return IndexError_InvalidFormat;
    }

    hd.vector_count = snapshot.visible_rows(block, hd.vector_count);
    if (hd.vector_count > 0) {
      *scan_count += hd.vector_count;
      DeletionMap deletion_map{};
      const int del_status = FetchFlatHeader(
          segment, get_block_deletion_map_offset(block.block_index),
          deletion_map);
      if (ailego_unlikely(del_status != 0)) {
        LOG_ERROR("Failed to get deletion map");
        return del_status;
      }
      int status;
      if (filter.is_valid() || deletion_map.is_dirty()) {
        status = this->search_block(query, block, &hd, 1.0, filter,
                                    &deletion_map, heap, context_stats);
      } else {
        *(context_stats->mutable_dist_calced_count()) += hd.vector_count;
        status = this->search_block(query, block, &hd, 1.0, heap);
      }
      if (status != 0) return status;
    }
    block = hd.next;
  }
  return 0;
}

int FlatStreamerEntity::search_batch_rows(
    const void *query, const IndexFilter &filter, uint32_t *scan_count,
    IndexDocumentHeap *heap, IndexContext::Stats *context_stats,
    FlatSearchScratch *scratch, size_t batch_size, const ScanSnapshot &snapshot,
    bool track_positions) const {
  const size_t stride = index_meta_.element_size();
  const size_t block_rows = block_vector_count();
  const size_t block_size = linear_block_size();
  const size_t metadata_size = sizeof(DeletionMap) + sizeof(BlockHeader);
  if (stride == 0 || block_rows == 0 || block_rows > 32 ||
      block_size < metadata_size ||
      block_rows > (block_size - metadata_size) / (stride + sizeof(uint64_t))) {
    return IndexError_InvalidFormat;
  }
  BlockLocation block = snapshot.head;
  const size_t capacity =
      std::min(batch_size ? batch_size : block_rows, snapshot.published);
  const bool need_positions = track_positions && !use_key_info_map_;
  auto &pointers = scratch->vector_ptrs;
  auto &keys = scratch->vector_keys;
  auto &positions = scratch->vector_positions;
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
  if (need_positions && positions.size() < capacity) positions.resize(capacity);
  if (distances.size() < capacity) distances.resize(capacity);
  if (has_extra_values && extra_values.size() < capacity)
    extra_values.resize(capacity);
  auto &topk = scratch->batch_topk;
  ResetBatchTopK(&topk, *heap);
  size_t count = 0;
  bool all_positional = true;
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
    if (!need_positions || all_positional) {
      topk.push_block(distances.data(), keys.data(), count);
    } else {
      for (size_t i = 0; i < count; ++i) {
        heap->emplace(keys[i], distances[i], positions[i]);
      }
    }
    count = 0;
    all_positional = true;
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
    uint64_t block_base_pos = 0;
    if (need_positions && !block_first_position(block, &block_base_pos)) {
      return IndexError_ReadData;
    }
    const size_t offset = get_block_offset(block.block_index);
    if (offset > segment->data_size() ||
        block_size > segment->data_size() - offset) {
      return IndexError_ReadData;
    }
    IndexStorage::MemoryBlock data;
    const uint8_t *body = base ? base + offset : nullptr;
    BlockOverwriteInfo overwrite_info;
    if (!body) {
      ActiveOverwriteRead read_guard;
      begin_block_slots_read(block.segment_id, block.block_index, &read_guard);
      const size_t bytes = segment->read(offset, data, block_size);
      end_block_slots_read(&read_guard, &overwrite_info);
      if (bytes != block_size) return segment->read_error();
      if (!data.data()) return IndexError_ReadData;
      body = static_cast<const uint8_t *>(data.data());
    }
    BlockHeader header;
    DeletionMap deleted;
    std::memcpy(&header, body + block_size - sizeof(header), sizeof(header));
    std::memcpy(deleted.bitset.data(), body + block_size - metadata_size,
                sizeof(deleted));
    if (header.vector_count > block_rows) return IndexError_ReadData;
    header.vector_count = snapshot.visible_rows(block, header.vector_count);
    *scan_count += header.vector_count;
    for (size_t row = 0; row < header.vector_count; ++row) {
      uint64_t key;
      std::memcpy(&key, body + block_rows * stride + row * sizeof(key),
                  sizeof(key));
      if (overwrite_info.slot_conflicted(static_cast<uint32_t>(row))) {
        if (deleted.test(row) || overwrite_info.slot_filtered_out(
                                     static_cast<uint32_t>(row), key, filter)) {
          ++(*context_stats->mutable_filtered_count());
          continue;
        }
        return IndexError_Busy;
      }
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
      if (need_positions) {
        const uint64_t pos = block_base_pos + row;
        all_positional &= (key == pos);
        positions[count] = static_cast<node_id_t>(pos);
      }
      if (++count == capacity) flush();
    }
    // Stable mappings are owned by the entity's segment cache. Other rows
    // must be consumed before this MemoryBlock is released; never copy them
    // into an arena just to fill a batch.
    if (!base) flush();
    block = header.next;
  }
  flush();
  if (!need_positions) {
    MergeBatchTopK(&topk, heap);
  } else {
    topk.finish();
    for (size_t i = 0; i < topk.size(); ++i) {
      const auto candidate = topk.result(i);
      heap->emplace(candidate.id, candidate.score,
                    static_cast<node_id_t>(candidate.id));
    }
  }
  return 0;
}

int FlatStreamerEntity::search_by_p_keys(const void *query,
                                         const std::vector<uint64_t> &p_keys,
                                         const IndexFilter &filter,
                                         IndexDocumentHeap *heap,
                                         FlatSearchScratch * /*scratch*/,
                                         size_t /*batch_size*/) const {
  if (use_external_vector_) return IndexError_Unsupported;
  for (uint64_t key : p_keys) {
    IndexStorage::MemoryBlock block;
    const int status = get_vector_by_key(key, block);
    if (status == IndexError_NoExist) continue;
    if (status != 0) return status;
    if (filter.is_valid() && filter(key)) continue;
    dist_t distance = 0;
    row_major_distance(query, block.data(), 1, &distance);
    heap->emplace(key, distance, kInvalidNodeId);
  }
  return 0;
}

int FlatStreamerEntity::read_block_payload(
    const BlockLocation &block, IndexStorage::MemoryBlock &vectors,
    IndexStorage::MemoryBlock &keys, BlockOverwriteInfo *overwrite_info) const {
  ActiveOverwriteRead read_guard;
  if (overwrite_info) {
    begin_block_slots_read(block.segment_id, block.block_index, &read_guard);
  } else if (!begin_block_overwrite_read(block.segment_id, block.block_index,
                                         &read_guard)) {
    return IndexError_Busy;
  }
  const auto segment = get_segment(block.segment_id);
  if (!segment) return IndexError_ReadData;
  const size_t rows = block_vector_count();
  const size_t vector_bytes = rows * index_meta_.element_size();
  const size_t key_bytes = rows * sizeof(uint64_t);
  const bool read = segment->read(get_block_vector_offset(block.block_index, 0),
                                  vectors, vector_bytes) == vector_bytes &&
                    segment->read(get_block_key_offset(block.block_index, 0),
                                  keys, key_bytes) == key_bytes;
  if (overwrite_info) {
    end_block_slots_read(&read_guard, overwrite_info);
  } else if (!end_overwrite_read(&read_guard)) {
    vectors.reset();
    keys.reset();
    return IndexError_Busy;
  }
  return read ? 0 : segment->read_error();
}

//! Search in a block
int FlatStreamerEntity::search_block(const void *query, const BlockLocation &bl,
                                     const BlockHeader *hd, float norm_val,
                                     IndexDocumentHeap *heap) const {
  if (ailego_unlikely(hd->vector_count > block_vector_count())) {
    return IndexError_InvalidFormat;
  }
  uint64_t block_base_pos = 0;
  if (!block_first_position(bl, &block_base_pos)) return IndexError_ReadData;
  std::vector<float> distances(block_vector_count());
  IndexStorage::MemoryBlock vecs_block, keys_block;
  const int status = read_block_payload(bl, vecs_block, keys_block);
  if (status != 0) return status;
  const char *vecs = reinterpret_cast<const char *>(vecs_block.data());
  const uint64_t *keys = reinterpret_cast<const uint64_t *>(keys_block.data());
  row_major_distance(query, vecs, hd->vector_count, distances.data());
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keys[k] != kInvalidKey) {
      heap->emplace(keys[k], distances[k] * norm_val,
                    static_cast<node_id_t>(block_base_pos + k));
    }
  }
  return 0;
}

//! Search in a block with filter
int FlatStreamerEntity::search_block(const void *query, const BlockLocation &bl,
                                     const BlockHeader *hd, float norm_val,
                                     const IndexFilter &filter,
                                     const DeletionMap *deletion_map,
                                     IndexDocumentHeap *heap,
                                     IndexContext::Stats *context_stats) const {
  if (ailego_unlikely(hd->vector_count > block_vector_count())) {
    return IndexError_InvalidFormat;
  }
  uint64_t block_base_pos = 0;
  if (!block_first_position(bl, &block_base_pos)) return IndexError_ReadData;
  std::vector<float> distances(block_vector_count());

  IndexStorage::MemoryBlock vecs_block, keys_block;
  BlockOverwriteInfo overwrite_info;
  const int status =
      read_block_payload(bl, vecs_block, keys_block, &overwrite_info);
  if (status != 0) return status;
  const char *vecs = reinterpret_cast<const char *>(vecs_block.data());
  const uint64_t *keys = reinterpret_cast<const uint64_t *>(keys_block.data());

  DeletionMap keeps;
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (overwrite_info.slot_conflicted(static_cast<uint32_t>(k))) {
      if (deletion_map->test(k) ||
          overwrite_info.slot_filtered_out(static_cast<uint32_t>(k), keys[k],
                                           filter)) {
        continue;
      }
      return IndexError_Busy;
    }
    if (!deletion_map->test(k) && keys[k] != kInvalidKey &&
        (!filter.is_valid() || !filter(keys[k]))) {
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
      row_major_distance(query, cur_vec, 1, distances.data() + k);
      ++(*context_stats->mutable_dist_calced_count());
    }
  }
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keeps.test(k)) {
      heap->emplace(keys[k], distances[k] * norm_val,
                    static_cast<node_id_t>(block_base_pos + k));
    } else {
      ++(*context_stats->mutable_filtered_count());
    }
  }
  return 0;
}

int FlatStreamerEntity::search_bf(const void *query, const IndexFilter &filter,
                                  IndexDocumentHeap *heap,
                                  IndexContext::Stats *context_stats) const {
  uint32_t scan_count = 0;
  return this->search(query, filter, &scan_count, heap, context_stats);
}

int FlatStreamerEntity::read_vector_by_position(
    uint32_t id, IndexStorage::MemoryBlock &block) const {
  block.reset();
  VectorLocation loc{};
  if (!locate_position(id, &loc)) return IndexError_NoExist;
  auto segment = this->get_segment(loc.segment_id);
  if (!segment ||
      segment->read(loc.offset, block, index_meta_.element_size()) !=
          index_meta_.element_size()) {
    LOG_ERROR("Failed to read vector by position, id=%u size=%u", id,
              index_meta_.element_size());
    block.reset();
    return segment ? segment->read_error() : IndexError_ReadData;
  }
  return 0;
}

uint32_t FlatStreamerEntity::slot_position(uint32_t segment, uint32_t block,
                                           uint32_t slot) const {
  std::lock_guard<std::mutex> lock(segments_mutex_);
  return static_cast<uint32_t>(segment_first_id_[segment] +
                               uint64_t{block} * block_vector_count() + slot);
}

const void *FlatStreamerEntity::get_vector_by_position(uint32_t id) const {
  static thread_local LegacyReadBuffer buffer;
  IndexStorage::MemoryBlock block;
  return get_vector_by_position(id, block) == 0
             ? buffer.assign(block, index_meta_.element_size())
             : nullptr;
}

int FlatStreamerEntity::get_vector_by_position(
    uint32_t id, IndexStorage::MemoryBlock &block) const {
  block.reset();
  if (use_external_vector_) return IndexError_Unsupported;
  uint64_t key = kInvalidKey;
  int status = get_key_by_position(id, &key);
  if (status != 0) return status;
  if (key == kInvalidKey) return IndexError_NoExist;
  DeletionMap deleted{};
  status = get_deletion_map_by_position(id, deleted);
  if (status != 0) return status;
  if (deleted.test(id % block_vector_count())) return IndexError_NoExist;
  return get_vector_for_live_position(id, key, block);
}

int FlatStreamerEntity::get_key_by_position(uint32_t id, uint64_t *key) const {
  VectorLocation loc{};
  size_t offset = 0;
  if (!locate_position(id, &loc, &offset)) return IndexError_NoExist;
  ActiveOverwriteRead read_guard;
  if (!begin_row_overwrite_read(loc, &read_guard)) return IndexError_Busy;
  const int status = FetchFlatHeader(get_segment(loc.segment_id), offset, *key);
  if (!end_overwrite_read(&read_guard)) return IndexError_Busy;
  return status;
}

int FlatStreamerEntity::get_live_keys_in_block(
    uint64_t first, size_t count, uint64_t *keys,
    const IndexFilter *filter) const {
  const size_t block_rows = block_vector_count();
  DeletionMap deleted;
  if (!keys || block_rows == 0 || block_rows > deleted.bitset.size() ||
      first % block_rows != 0 || count > block_rows)
    return IndexError_InvalidArgument;
  if (count == 0) return 0;
  VectorLocation location{};
  size_t key_offset = 0;
  const size_t published = vector_count();
  if (first >= published || count > published - first ||
      !locate_position(first, &location, &key_offset)) {
    return IndexError_NoExist;
  }
  const uint32_t block =
      static_cast<uint32_t>(location.offset / linear_block_size());
  const bool has_filter = filter && filter->is_valid();
  ActiveOverwriteRead read_guard;
  BlockOverwriteInfo overwrite_info;
  if (has_filter) {
    begin_block_slots_read(location.segment_id, block, &read_guard);
  } else if (!begin_block_overwrite_read(location.segment_id, block,
                                         &read_guard)) {
    return IndexError_Busy;
  }
  const auto segment = get_segment(location.segment_id);
  const int status =
      FetchFlatHeader(segment, get_block_deletion_map_offset(block), deleted);
  if (status != 0) {
    if (has_filter) {
      end_block_slots_read(&read_guard, &overwrite_info);
      return overwrite_info.conflicted_slots ? IndexError_Busy : status;
    }
    return end_overwrite_read(&read_guard) ? status : IndexError_Busy;
  }
  const size_t bytes = count * sizeof(*keys);
  if (segment->fetch(key_offset, keys, bytes) != bytes) {
    if (has_filter) {
      end_block_slots_read(&read_guard, &overwrite_info);
      return overwrite_info.conflicted_slots ? IndexError_Busy
                                             : segment->read_error();
    }
    return end_overwrite_read(&read_guard) ? segment->read_error()
                                           : IndexError_Busy;
  }

  {
    std::shared_lock<ailego::SharedMutex> lock(key_info_map_lock_,
                                               std::defer_lock);
    if (use_key_info_map_) lock.lock();
    if (has_filter) {
      end_block_slots_read(&read_guard, &overwrite_info);
    } else if (!end_overwrite_read(&read_guard)) {
      return IndexError_Busy;
    }
    for (size_t slot = 0; slot < count; ++slot) {
      uint64_t &key = keys[slot];
      if (has_filter &&
          overwrite_info.slot_conflicted(static_cast<uint32_t>(slot))) {
        // Defer user filter evaluation until after key_info_map_lock_ is
        // released so callbacks never run under the ID map lock.
        continue;
      }
      if (deleted.test(slot) || key == kInvalidKey) {
        key = kInvalidKey;
        continue;
      }
      if (!use_key_info_map_) {
        bool superseded = false;
        const int sup_status =
            is_superseded_non_positional_row(first + slot, key, &superseded);
        if (sup_status != 0) return sup_status;
        if (superseded) key = kInvalidKey;
        continue;
      }
      if (!key_info_map_) {
        key = kInvalidKey;
        continue;
      }
      const auto binding = key_info_map_->find(key);
      if (binding == key_info_map_->end() ||
          binding->second.segment_id != location.segment_id ||
          binding->second.offset !=
              location.offset + slot * stored_vector_size())
        key = kInvalidKey;
    }
  }
  if (has_filter && overwrite_info.conflicted_slots != 0) {
    for (size_t slot = 0; slot < count; ++slot) {
      if (!overwrite_info.slot_conflicted(static_cast<uint32_t>(slot))) {
        continue;
      }
      if (deleted.test(slot) ||
          overwrite_info.slot_filtered_out(static_cast<uint32_t>(slot),
                                           keys[slot], *filter)) {
        keys[slot] = kInvalidKey;
        continue;
      }
      return IndexError_Busy;
    }
  }
  return 0;
}

int FlatStreamerEntity::get_block_deletion_map_value(
    uint32_t segment_id, uint32_t block_index, DeletionMap *deleted) const {
  if (!deleted) return IndexError_InvalidArgument;
  return FetchFlatHeader(get_segment(segment_id),
                         get_block_deletion_map_offset(block_index), *deleted);
}

int FlatStreamerEntity::is_superseded_non_positional_row(
    uint64_t pos, uint64_t key, bool *superseded) const {
  *superseded = false;
  if (key == kInvalidKey || key == pos || key >= vector_count()) return 0;
  VectorLocation pos_loc{};
  size_t pos_key_offset = 0;
  uint32_t pos_block = 0;
  uint32_t pos_slot = 0;
  if (!locate_position(key, &pos_loc, &pos_key_offset, &pos_block, &pos_slot)) {
    return 0;
  }
  ActiveOverwriteRead read_guard;
  if (!begin_row_overwrite_read(pos_loc, &read_guard)) return IndexError_Busy;
  const auto segment = get_segment(pos_loc.segment_id);
  DeletionMap pos_deleted{};
  int status = FetchFlatHeader(
      segment, get_block_deletion_map_offset(pos_block), pos_deleted);
  if (status != 0) {
    return end_overwrite_read(&read_guard) ? status : IndexError_Busy;
  }
  uint64_t pos_key = kInvalidKey;
  if (!pos_deleted.test(pos_slot)) {
    status = FetchFlatHeader(segment, pos_key_offset, pos_key);
    if (status != 0) {
      return end_overwrite_read(&read_guard) ? status : IndexError_Busy;
    }
  }
  if (!end_overwrite_read(&read_guard)) return IndexError_Busy;
  *superseded = (!pos_deleted.test(pos_slot) && pos_key == key);
  return 0;
}

int FlatStreamerEntity::is_authoritative_slot(uint32_t segment_id,
                                              uint32_t block_index,
                                              uint32_t slot, uint64_t key,
                                              bool *live) const {
  if (!live) return IndexError_InvalidArgument;
  *live = false;
  if (key == kInvalidKey) return 0;
  if (use_key_info_map_) {
    const VectorLocation location(segment_id, false,
                                  get_block_vector_offset(block_index, slot));
    std::shared_lock<ailego::SharedMutex> lock(key_info_map_lock_);
    if (!key_info_map_) return 0;
    const auto binding = key_info_map_->find(key);
    *live = (binding != key_info_map_->end() && binding->second == location);
    return 0;
  }
  uint64_t pos = 0;
  {
    std::lock_guard<std::mutex> lock(segments_mutex_);
    if (segment_id >= segment_first_id_.size()) return IndexError_ReadData;
    pos = segment_first_id_[segment_id] +
          uint64_t{block_index} * block_vector_count() + slot;
  }
  if (key == pos) {
    *live = true;
    return 0;
  }
  bool superseded = false;
  const int status = is_superseded_non_positional_row(pos, key, &superseded);
  if (status != 0) return status;
  *live = !superseded;
  return 0;
}

int FlatStreamerEntity::get_deletion_map_by_position(
    uint32_t id, DeletionMap &deleted) const {
  VectorLocation loc{};
  if (!locate_position(id, &loc)) return IndexError_NoExist;
  return FetchFlatHeader(
      get_segment(loc.segment_id),
      get_block_deletion_map_offset(loc.offset / linear_block_size()), deleted);
}

int FlatContiguousStreamerEntity::search(
    const void *query, const IndexFilter &filter, uint32_t *scan_count,
    IndexDocumentHeap *heap, IndexContext::Stats *context_stats,
    FlatSearchScratch *scratch, size_t batch_size, bool track_positions) const {
  auto storage = load_contiguous_storage();
  if (!storage) {
    return FlatStreamerEntity::search(query, filter, scan_count, heap,
                                      context_stats, scratch, batch_size,
                                      track_positions);
  }

  FlatSearchScratch local_scratch;
  if (!scratch) {
    scratch = &local_scratch;
  }
  if (batch_size == 0) {
    batch_size = block_vector_count();
  }
  if (scan_count) {
    *scan_count += storage->vector_count - storage->deleted_count;
  }
  return evaluate_distances(*storage, query, nullptr, filter, batch_size,
                            scratch, context_stats, heap);
}

int FlatContiguousStreamerEntity::search_by_p_keys(
    const void *query, const std::vector<uint64_t> &p_keys,
    const IndexFilter &filter, IndexDocumentHeap *heap,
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
  if (!storage || !storage->vector_memory || keys.size() < topk ||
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
  // Use the same heap operations and score-only ordering as IndexDocumentHeap,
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

int FlatContiguousStreamerEntity::build_contiguous_memory() {
  degrade_to_mmap();

  const size_t count = vector_count();
  if (count == 0) {
    return 0;
  }

  const size_t vector_size = meta().element_size();
  const size_t stride =
      (vector_size + kVectorAlignment - 1) & ~(kVectorAlignment - 1);
  const size_t data_size = count * stride;
  const size_t allocation_size =
      ailego::MemoryHelper::AlignHugePageSize(data_size);
  char *raw = static_cast<char *>(
      ailego::MemoryHelper::AllocateHugePage(allocation_size));
  if (!raw) {
    LOG_ERROR("Failed to allocate Flat contiguous memory, size=%zu",
              allocation_size);
    return IndexError_Runtime;
  }

  auto storage = std::make_shared<ContiguousStorage>();
  storage->vector_memory =
      std::shared_ptr<char>(raw, ContiguousDeleter{allocation_size});
  storage->vector_stride = stride;
  storage->vector_count = count;

  const size_t block_rows = block_vector_count();
  DeletionMap deleted;
  for (uint32_t id = 0; id < count; ++id) {
    const size_t slot = id % block_rows;
    if (slot == 0) {
      const int ret = get_deletion_map_by_position(id, deleted);
      if (ret != 0) return ret;
    }
    if (deleted.test(slot)) {
      if (storage->deleted_rows.empty()) storage->deleted_rows.resize(count);
      storage->deleted_rows[id] = true;
      ++storage->deleted_count;
    }

    IndexStorage::MemoryBlock block;
    uint64_t vector_key = kInvalidKey;
    int ret = get_key(id, &vector_key);
    if (ret == 0) ret = read_vector_by_position(id, block);
    if (ret != 0 || block.data() == nullptr) {
      LOG_ERROR("Failed to load Flat vector into contiguous memory, id=%u", id);
      return ret != 0 ? ret : IndexError_ReadData;
    }
    std::memcpy(raw + static_cast<size_t>(id) * stride, block.data(),
                vector_size);
    // An empty table encodes an identity mapping, verified while loading.
    // Materialize the prefix only if a stored key breaks that invariant.
    if (vector_key != id && storage->position_to_key.empty()) {
      storage->position_to_key.resize(count);
      std::iota(storage->position_to_key.begin(),
                storage->position_to_key.begin() + id, uint64_t{0});
    }
    if (!storage->position_to_key.empty()) {
      storage->position_to_key[id] = vector_key;
    }
  }
  if (use_key_info_map() && !storage->position_to_key.empty()) {
    copy_key_positions(storage->key_to_position);
    // Full scans retain the physical rows selected by the key directory.
    auto &keys = storage->position_to_key;
    std::fill(keys.begin(), keys.end(), kInvalidKey);
    for (const auto &[key, position] : storage->key_to_position) {
      if (position < keys.size()) keys[position] = key;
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
                                                     uint32_t element_size,
                                                     bool require_new) {
  degrade_to_mmap();
  return FlatStreamerEntity::add_vector_with_id(id, query, element_size,
                                                require_new);
}

const void *FlatContiguousStreamerEntity::get_vector_ptr_by_key(
    const ContiguousStorage &storage, uint64_t key) const {
  const auto live_vector = [&](size_t position) -> const void * {
    return storage.is_deleted(position) ? nullptr
                                        : get_vector_ptr(storage, position);
  };
  if (storage.position_to_key.empty()) {
    return key < storage.vector_count ? live_vector(key) : nullptr;
  }
  if (!use_key_info_map()) {
    return key < storage.position_to_key.size() &&
                   storage.position_to_key[key] != kInvalidKey
               ? live_vector(key)
               : nullptr;
  }
  const auto it = storage.key_to_position.find(key);
  return it == storage.key_to_position.end() ? nullptr
                                             : live_vector(it->second);
}

const void *FlatContiguousStreamerEntity::get_vector_ptr(
    const ContiguousStorage &storage, size_t position) const {
  if (!storage.vector_memory || position >= storage.vector_count) {
    return nullptr;
  }
  return storage.vector_memory.get() + position * storage.vector_stride;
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

int FlatStreamerEntity::resolve_key_locked(uint64_t key,
                                           VectorLocation *location) const {
  if (!use_key_info_map_) {
    if (key >= kInvalidNodeId) return IndexError_NoExist;
    uint64_t stored = kInvalidKey;
    const int status = get_key_by_position(static_cast<uint32_t>(key), &stored);
    if (status != 0) return status;
    if (stored == kInvalidKey) return IndexError_NoExist;
    DeletionMap deleted{};
    const int del_status =
        get_deletion_map_by_position(static_cast<uint32_t>(key), deleted);
    if (del_status != 0) return del_status;
    if (deleted.test(key % block_vector_count())) return IndexError_NoExist;
    return locate_position(key, location) ? 0 : IndexError_NoExist;
  }
  if (key == kInvalidKey) return IndexError_NoExist;
  if (!key_info_map_) return IndexError_NoExist;
  const auto mapped = key_info_map_->find(key);
  if (mapped == key_info_map_->end()) return IndexError_NoExist;
  *location = mapped->second;
  return 0;
}

int FlatStreamerEntity::get_vector_by_key(
    uint64_t key, IndexStorage::MemoryBlock &block) const try {
  block.reset();
  if (!storage_) return IndexError_NoReady;
  if (use_external_vector_) return IndexError_Unsupported;
  VectorLocation location;
  ActiveOverwriteRead read_guard;
  {
    std::shared_lock<ailego::SharedMutex> lock(key_info_map_lock_,
                                               std::defer_lock);
    if (use_key_info_map_) lock.lock();
    const int status = resolve_key_locked(key, &location);
    if (status != 0) return status;
    if (!begin_row_overwrite_read(location, &read_guard))
      return IndexError_Busy;
  }

  const auto segment = get_segment(location.segment_id);
  if (!segment) return IndexError_ReadData;
  const int status = ReadFlatVector(*segment, location.offset,
                                    index_meta_.element_size(), block);
  if (!end_overwrite_read(&read_guard)) {
    block.reset();
    return IndexError_Busy;
  }
  return status;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::get_vector_for_live_position(
    uint32_t id, uint64_t expected_key, IndexStorage::MemoryBlock &block) const
    try {
  block.reset();
  if (!storage_) return IndexError_NoReady;
  if (use_external_vector_) return IndexError_Unsupported;
  VectorLocation location{};
  size_t key_offset = 0;
  if (!locate_position(id, &location, &key_offset)) return IndexError_NoExist;
  ActiveOverwriteRead read_guard;
  if (!begin_row_overwrite_read(location, &read_guard)) return IndexError_Busy;
  const auto segment = get_segment(location.segment_id);
  if (!segment) return IndexError_ReadData;
  if (overwrite_state_) {
    uint64_t current_key = kInvalidKey;
    const int key_status = FetchFlatHeader(segment, key_offset, current_key);
    if (key_status != 0) {
      return end_overwrite_read(&read_guard) ? key_status : IndexError_Busy;
    }
    if (current_key != expected_key) return IndexError_Busy;
  }
  const int status = ReadFlatVector(*segment, location.offset,
                                    index_meta_.element_size(), block);
  if (!end_overwrite_read(&read_guard)) {
    block.reset();
    return IndexError_Busy;
  }
  return status;
} catch (const std::bad_alloc &) {
  block.reset();
  return IndexError_NoMemory;
}

int FlatStreamerEntity::get_vectors_by_key(
    const uint64_t *keys, uint32_t count,
    std::vector<IndexStorage::MemoryBlock> &blocks) const try {
  blocks.clear();
  if (!storage_) return IndexError_NoReady;
  if (use_external_vector_) return IndexError_Unsupported;
  if (!keys && count) return IndexError_InvalidArgument;
  if (!count) return 0;
  if (count > blocks.max_size()) return IndexError_NoMemory;

  const bool use_pool_budget = use_pool_budget_;
  const bool track_overwrites = overwrite_state_ != nullptr;
  constexpr size_t kInlineBatch = 128;
  std::array<VectorLocation, kInlineBatch> inline_locs;
  std::array<ActiveOverwriteRead::RowKey, kInlineBatch> inline_keys;
  ailego::ConditionalBudgetedVector<VectorLocation> heap_locs{
      ailego::ConditionalBudgetedAllocator<VectorLocation>{use_pool_budget}};
  ailego::ConditionalBudgetedVector<ActiveOverwriteRead::RowKey> heap_keys{
      ailego::ConditionalBudgetedAllocator<ActiveOverwriteRead::RowKey>{
          use_pool_budget}};
  auto *locs = inline_locs.data();
  ActiveOverwriteRead::RowKey *row_keys =
      track_overwrites ? inline_keys.data() : nullptr;
  if (count > inline_locs.size()) {
    heap_locs.resize(count);
    locs = heap_locs.data();
    if (track_overwrites) {
      heap_keys.resize(count);
      row_keys = heap_keys.data();
    }
  }
  // Declared after inline_keys/heap_keys so guard unregisters before row_keys
  // storage is destroyed on every exit path.
  ActiveOverwriteRead read_guard;
  {
    std::shared_lock<ailego::SharedMutex> lock(key_info_map_lock_,
                                               std::defer_lock);
    if (use_key_info_map_) lock.lock();
    for (uint32_t i = 0; i < count; ++i) {
      const int resolved = resolve_key_locked(keys[i], &locs[i]);
      if (resolved != 0) return resolved;
      if (track_overwrites) {
        uint32_t block_index = 0;
        uint32_t slot = 0;
        decode_location(locs[i], &block_index, &slot);
        row_keys[i] = {locs[i].segment_id, block_index, slot};
      }
    }
    if (track_overwrites &&
        !begin_batch_overwrite_read(row_keys, count, &read_guard)) {
      return IndexError_Busy;
    }
  }

  if (count > blocks.capacity()) {
    if (use_pool_budget) {
      ailego::MemoryReservation reservation;
      reservation.add_for_allocation(sizeof(blocks.front()) * count,
                                     [&] { blocks.reserve(count); });
    } else {
      blocks.reserve(count);
    }
  }
  const size_t bytes = index_meta_.element_size();

  IndexStorage::Segment::Pointer segment;
  size_t segment_id = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const auto &loc = locs[i];
    if (!segment || loc.segment_id != segment_id) {
      segment_id = loc.segment_id;
      segment = get_segment(segment_id);
    }
    if (!segment) {
      blocks.clear();
      return IndexError_ReadData;
    }
    IndexStorage::MemoryBlock block;
    const int status = ReadFlatVector(*segment, loc.offset, bytes, block);
    if (!read_guard.is_current()) {
      blocks.clear();
      return IndexError_Busy;
    }
    if (status != 0) {
      blocks.clear();
      return status;
    }
    blocks.push_back(std::move(block));
  }
  if (!end_overwrite_read(&read_guard)) {
    blocks.clear();
    return IndexError_Busy;
  }
  return 0;
} catch (const std::bad_alloc &) {
  blocks.clear();
  return IndexError_NoMemory;
}

int FlatStreamerEntity::retain_stable_data(
    std::shared_ptr<const void> *lifetime) const {
  if (!lifetime) return IndexError_InvalidArgument;
  // MBT_MMAP also describes caller-managed scratch, so its tag alone cannot
  // establish that iterator data remains valid across reads.
  if (use_external_vector_ || !storage_ || !IsMappedFileStorage(*storage_)) {
    return IndexError_NotImplemented;
  }
  *lifetime = storage_;
  return 0;
}

std::unique_ptr<FlatStreamerEntity::Iterator>
FlatStreamerEntity::create_flat_iterator_or_throw() const {
  // An external scan requires a request-bound source.
  if (use_external_vector_ || !storage_) return nullptr;
  auto entity = std::make_shared<FlatStreamerEntity>(stats_);
  // Read published_count_ with acquire before copying segments_ so every
  // segment covering rows [0, published) is guaranteed to be visible without
  // serializing iterator creation behind writer storage I/O on mutex_.
  const size_t published = vector_count();
  entity->index_meta_ = index_meta_;
  entity->storage_ = storage_;
  entity->use_pool_budget_ = use_pool_budget_;
  decltype(entity->segments_)(
      ailego::ConditionalBudgetedAllocator<IndexStorage::Segment::Pointer>(
          use_pool_budget_))
      .swap(entity->segments_);
  entity->overwrite_state_ = overwrite_state_;
  entity->meta_.header.block_size = meta_.header.block_size;
  entity->meta_.header.block_vector_count = meta_.header.block_vector_count;
  entity->published_count_.store(published, std::memory_order_relaxed);
  for (;;) {
    size_t seg_count = 0;
    {
      std::lock_guard<std::mutex> segments_lock(segments_mutex_);
      seg_count = segments_.size();
      if (entity->segments_.capacity() >= seg_count) {
        entity->segments_.assign(segments_.begin(), segments_.end());
        break;
      }
    }
    entity->segments_.reserve(seg_count);
  }
  // Only the segment handles and layout are needed for sequential reads.
  for (auto &segment : entity->segments_) {
    segment = segment->clone();
    if (!segment) return nullptr;
  }

  return std::make_unique<Iterator>(entity);
}

IndexProvider::Iterator::Pointer FlatStreamerEntity::create_iterator_or_throw()
    const {
  return create_logical_iterator_or_throw(false);
}

IndexProvider::Iterator::Pointer FlatStreamerEntity::creater_iterator(
    bool include_empty) const try {
  return create_logical_iterator_or_throw(include_empty);
} catch (const std::bad_alloc &) {
  return IndexProvider::Iterator::Pointer(new (std::nothrow)
                                              Iterator(IndexError_NoMemory));
}

IndexProvider::Iterator::Pointer
FlatStreamerEntity::create_logical_iterator_or_throw(bool include_empty) const {
  class LogicalIterator final : public IndexProvider::Iterator {
   public:
    LogicalIterator(const FlatStreamerEntity *owner,
                    std::unique_ptr<FlatStreamerEntity::Iterator> raw,
                    bool include_empty)
        : owner_(owner),
          lifetime_(owner->iterator_lifetime_),
          raw_(std::move(raw)),
          include_empty_(include_empty) {
      seek();
    }
    bool is_valid() const override {
      return !lifetime_.expired() && status_ == 0 && raw_->is_valid();
    }
    int status() const override {
      if (lifetime_.expired()) return IndexError_NoReady;
      return status_ ? status_ : raw_->status();
    }
    uint64_t key() const override {
      return is_valid() ? key_ : kInvalidKey;
    }
    const void *data() const override {
      if (!is_valid()) return nullptr;
      if (key_ != kInvalidKey) return raw_->data();
      // A concurrent fill can invalidate the observed hole. Detect it
      // without fetching a payload for an empty slot.
      if (raw_->observed_key_changed()) status_ = IndexError_Busy;
      return nullptr;
    }
    void next() override {
      if (is_valid()) {
        raw_->next();
        seek();
      }
    }

   private:
    void seek() {
      while (raw_->is_valid()) {
        key_ = raw_->key();
        if (raw_->status() != 0) {
          status_ = raw_->status();
          return;
        }
        if (key_ != kInvalidKey) {
          DeletionMap deleted{};
          status_ = owner_->get_block_deletion_map_value(
              raw_->segment_id(), raw_->block_index(), &deleted);
          if (status_ != 0) return;
          bool live = false;
          if (!deleted.test(raw_->slot())) {
            status_ = owner_->is_authoritative_slot(raw_->segment_id(),
                                                    raw_->block_index(),
                                                    raw_->slot(), key_, &live);
            if (status_ != 0) return;
          }
          if (!live) key_ = kInvalidKey;
        }
        if (include_empty_ || key_ != kInvalidKey) return;
        raw_->next();
      }
      status_ = raw_->status();
    }
    const FlatStreamerEntity *owner_;
    std::weak_ptr<const uint8_t> lifetime_;
    std::unique_ptr<FlatStreamerEntity::Iterator> raw_;
    bool include_empty_;
    uint64_t key_{kInvalidKey};
    mutable int status_{0};
  };
  auto raw = create_flat_iterator_or_throw();
  if (!raw) return nullptr;
  return std::make_unique<LogicalIterator>(this, std::move(raw), include_empty);
}

size_t FlatStreamerEntity::live_count() const {
  if (use_key_info_map_) {
    std::shared_lock<ailego::SharedMutex> lock(key_info_map_lock_);
    return key_info_map_ ? key_info_map_->size() : 0;
  }
  return live_vector_count_.load(std::memory_order_acquire);
}

int FlatStreamerEntity::rebuild_live_count() {
  const size_t rows = block_vector_count();
  std::array<uint64_t, 32> keys;
  if (!rows || rows > keys.size()) return IndexError_InvalidFormat;
  size_t count = 0;
  bool aliases = false;
  for (size_t first = 0, total = vector_count(); first < total; first += rows) {
    const size_t n = std::min(rows, total - first);
    const int status = get_live_keys_in_block(first, n, keys.data());
    if (status != 0) return status;
    for (size_t i = 0; i < n; ++i) {
      if (keys[i] == kInvalidKey) continue;
      ++count;
      aliases |= keys[i] != first + i;
    }
  }
  has_non_positional_rows_ = aliases;
  live_vector_count_.store(count, std::memory_order_release);
  return 0;
}

int FlatStreamerEntity::count_live_key(uint64_t key, size_t *count) const {
  *count = 0;
  const size_t rows = block_vector_count();
  std::array<uint64_t, 32> keys;
  if (!rows || rows > keys.size()) return IndexError_InvalidFormat;
  for (size_t first = 0, total = vector_count(); first < total; first += rows) {
    const size_t n = std::min(rows, total - first);
    const int status = get_live_keys_in_block(first, n, keys.data());
    if (status != 0) return status;
    for (size_t i = 0; i < n; ++i) *count += keys[i] == key;
  }
  return 0;
}

FlatStreamerEntity::Iterator::Iterator(
    const FlatStreamerEntity::Pointer &entity)
    : entity_(entity),
      buffered_(entity->storage_->vec_buffer_pool() != nullptr),
      element_size_(entity->index_meta_.element_size()),
      remaining_(entity->vector_count()) {
  read_next_block();
}

void FlatStreamerEntity::Iterator::read_next_block() {
  if (remaining_ == 0) return;
  window_end_ = 0;
  const size_t block_size = entity_->linear_block_size();
  while (segment_id_ < entity_->segments_.size()) {
    auto &segment = entity_->segments_[segment_id_];
    const size_t off = block_index_ * block_size;
    if (off + block_size > segment->data_size()) {
      ++segment_id_;
      block_index_ = 0;
      continue;
    }
    BlockHeader header{};
    if (buffered_) {
      status_ =
          FetchFlatHeader(segment, off + block_size - sizeof(header), header);
      if (status_ != 0) return;
    } else {
      block_.reset();
      if (segment->read(off, block_, block_size) != block_size) {
        status_ = segment->read_error();
        return;
      }
      data_ = block_.data();
      std::memcpy(
          &header,
          static_cast<const char *>(data_) + block_size - sizeof(header),
          sizeof(header));
    }
    if (header.vector_count == 0) {
      ++block_index_;
      continue;
    }
    if (header.vector_count > entity_->block_vector_count()) {
      status_ = IndexError_InvalidFormat;
      return;
    }
    block_vector_count_ = std::min<size_t>(header.vector_count, remaining_);
    block_vector_index_ = 0;
    if (buffered_) {
      read_key_batch();
      return;
    }
    keys_ = reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const char *>(data_) +
        element_size_ * entity_->block_vector_count());
    return;
  }

  status_ = IndexError_ReadData;
}

void FlatStreamerEntity::Iterator::read_key_batch() const try {
  if (status_ != 0) return;
  fetch_key_batch();
} catch (const std::bad_alloc &) {
  status_ = IndexError_NoMemory;
}

void FlatStreamerEntity::Iterator::fetch_key_batch() const {
  const uint32_t first = block_vector_index_ - block_vector_index_ % kKeyBatch;
  if (!entity_->begin_key_batch_overwrite_read(
          segment_id_, block_index_, first, block_vector_index_, &key_read_)) {
    status_ = IndexError_Busy;
    return;
  }
  const size_t count = std::min(kKeyBatch, size_t{block_vector_count_ - first});
  const size_t bytes = count * sizeof(key_batch_.front());
  const size_t offset = entity_->get_block_key_offset(block_index_, first);
  const auto &segment = entity_->segments_[segment_id_];
  const size_t read = segment->fetch(offset, key_batch_.data(), bytes);
  if (!key_slot_is_current()) {
    key_read_.unregister();
    status_ = IndexError_Busy;
  } else if (read != bytes) {
    key_read_.unregister();
    status_ = segment->read_error();
  } else {
    window_end_ = 0;
  }
}

const void *FlatStreamerEntity::Iterator::read_vector() const try {
  if (status_ != 0) return nullptr;
  if (!keys_are_current()) {
    const uint64_t previous_key = buffered_key();
    fetch_key_batch();
    if (status_ != 0) return nullptr;
    // The caller may already have used the old key to filter this row.
    if (key_observed_ && buffered_key() != previous_key) {
      status_ = IndexError_Busy;
      return nullptr;
    }
  }
  const size_t size = element_size_;
  if (size == 0) {
    status_ = IndexError_InvalidFormat;
    return nullptr;
  }
  const size_t offset =
      entity_->get_block_vector_offset(block_index_, block_vector_index_);
  const auto &segment = entity_->segments_[segment_id_];
  if (consecutive_payload_ && can_batch_payload_) {
    // Sequential payload consumers benefit from contiguous copies, while
    // key-only scans never admit a payload buffer. Read ahead within the page
    // already needed for this row to keep a cold later page from stalling it.
    constexpr size_t kMaxWindowBytes = 64 * 1024;
    const size_t in_page =
        (segment->data_offset() + offset) % ailego::kVectorPageSize;
    const size_t window =
        std::min(kMaxWindowBytes, ailego::kVectorPageSize - in_page);
    const size_t count = std::min(
        window / size, size_t{block_vector_count_ - block_vector_index_});
    if (count > 1) {
      if (try_read_payload_window(*segment, offset, count * size)) {
        const uint32_t clean_end =
            entity_->overwrite_state_
                ? key_read_.clean_window_end(
                      block_vector_index_,
                      static_cast<uint32_t>(block_vector_index_ + count))
                : static_cast<uint32_t>(block_vector_index_ + count);
        if (clean_end == block_vector_index_) {
          status_ = IndexError_Busy;
          return nullptr;
        }
        window_start_ = block_vector_index_;
        window_end_ = clean_end;
        data_ = row_.data();
        return data_;
      }
      can_batch_payload_ = false;
      if (row_.size() > size) row_ = {};
    }
  }
  if (row_.size() < size) row_.resize(size, AILEGO_CACHE_LINE_SIZE);
  size_t read = segment->fetch(offset, row_.data(), size);
  // A retained window can compete with a cold single-row read.
  if (read != size && row_.size() > size &&
      segment->read_error() == IndexError_NoMemory) {
    can_batch_payload_ = false;
    row_ = {};
    row_.resize(size, AILEGO_CACHE_LINE_SIZE);
    read = segment->fetch(offset, row_.data(), size);
  }
  if (!keys_are_current()) {
    status_ = IndexError_Busy;
    return nullptr;
  }
  if (read != size) {
    status_ = segment->read_error();
    return nullptr;
  }
  data_ = row_.data();
  return data_;
} catch (const std::bad_alloc &) {
  status_ = IndexError_NoMemory;
  return nullptr;
}

bool FlatStreamerEntity::Iterator::try_read_payload_window(
    const IndexStorage::Segment &segment, size_t offset, size_t bytes) const
    try {
  if (row_.size() < bytes) {
    row_.resize_optional(bytes, AILEGO_CACHE_LINE_SIZE);
  }
  return segment.fetch(offset, row_.data(), bytes) == bytes;
} catch (const std::bad_alloc &) {
  return false;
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
  if (ailego_unlikely(!index_meta_segment)) {
    LOG_ERROR("Failed to get segment IndexMeta");
    return IndexError_Runtime;
  }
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
  segment_first_id_.push_back(0);
  non_positional_key_counts_.clear();
  non_positional_keys_ready_ = true;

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
    return segment->read_error();
  }
  if (!data_block.data()) {
    LOG_ERROR("Failed to read storage, size=%zu", segment->data_size());
    return IndexError_ReadData;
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
  bool mapped = use_key_info_map_;
  index_meta_.streamer_params().get(PARAM_FLAT_USE_ID_MAP, &mapped);
  if (!StreamerKeyModeMatches(index_meta, PARAM_FLAT_USE_ID_MAP, mapped)) {
    return IndexError_Mismatch;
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
  std::memset(meta_.reserved_, 0, sizeof(meta_.reserved_));
  meta_.segment_size = segment_size;
  return 0;
}

int FlatStreamerEntity::load_segment_keys_to_map(BlockLocation block) {
  while (is_valid_block(block)) {
    if (block.segment_id >= segments_.size()) return IndexError_InvalidFormat;
    const auto &segment = segments_[block.segment_id];
    if (block.block_index >= segment->data_size() / linear_block_size())
      return IndexError_InvalidFormat;

    BlockHeader header{};
    int status = FetchFlatHeader(
        segment, get_block_header_offset(block.block_index), header);
    if (status != 0) return status;
    if (header.vector_count > block_vector_count())
      return IndexError_InvalidFormat;
    DeletionMap deleted{};
    status = FetchFlatHeader(
        segment, get_block_deletion_map_offset(block.block_index), deleted);
    if (status != 0) return status;

    constexpr size_t kKeyBatch = 128;
    std::array<uint64_t, kKeyBatch> keys;
    for (uint32_t slot = 0; slot < header.vector_count;) {
      const size_t count =
          std::min<size_t>(keys.size(), header.vector_count - slot);
      const size_t bytes = count * sizeof(keys.front());
      if (segment->fetch(get_block_key_offset(block.block_index, slot),
                         keys.data(), bytes) != bytes)
        return segment->read_error();
      for (size_t i = 0; i < count; ++i, ++slot) {
        const uint64_t key = keys[i];
        if (deleted.test(slot) || key == kInvalidKey) continue;
        VectorLocation location(
            block.segment_id, false,
            get_block_vector_offset(block.block_index, slot));
        if (!key_info_map_) key_info_map_ = make_key_map();
        auto [found, inserted] = key_info_map_->try_emplace(key, location);
        if (inserted) {
          if (use_external_vector_) id_key_vector_.push_back(key);
          continue;
        }
        // A positional write publishes this row over an existing alias.
        // Rebuild the same binding regardless of block/segment traversal order.
        if (should_replace_key_binding(key, found->second, location)) {
          found->second = location;
        }
      }
    }
    block = header.next;
  }
  return 0;
}

bool FlatStreamerEntity::should_replace_key_binding(
    uint64_t key, const VectorLocation &existing,
    const VectorLocation &candidate) const {
  if (use_external_vector_) {
    return candidate.segment_id > existing.segment_id ||
           (candidate.segment_id == existing.segment_id &&
            candidate.offset > existing.offset);
  }
  const uint64_t existing_pos = position_for_location(existing);
  const uint64_t candidate_pos = position_for_location(candidate);
  const bool candidate_positional = key == candidate_pos;
  const bool existing_positional = key == existing_pos;
  return candidate_positional ||
         (!existing_positional && candidate_pos > existing_pos);
}

int FlatStreamerEntity::ensure_non_positional_keys_loaded() {
  if (non_positional_keys_ready_) return 0;
  BlockLocation block{};
  const int head_status = FetchFlatHeader(get_segment(0), 0, block);
  if (head_status != 0) return head_status;
  NonPositionalKeyTable rebuilt(use_pool_budget_);
  constexpr size_t kKeyBatch = 128;
  std::array<uint64_t, kKeyBatch> keys;
  while (is_valid_block(block)) {
    const auto segment = get_segment(block.segment_id);
    if (!segment) return IndexError_ReadData;
    BlockHeader header{};
    int status = FetchFlatHeader(
        segment, get_block_header_offset(block.block_index), header);
    if (status != 0) return status;
    if (header.vector_count > block_vector_count()) {
      return IndexError_InvalidFormat;
    }
    DeletionMap deleted{};
    status = FetchFlatHeader(
        segment, get_block_deletion_map_offset(block.block_index), deleted);
    if (status != 0) return status;
    const uint64_t first_id =
        segment_first_id_[block.segment_id] +
        uint64_t{block.block_index} * block_vector_count();
    for (uint32_t slot = 0; slot < header.vector_count;) {
      const size_t count =
          std::min<size_t>(keys.size(), header.vector_count - slot);
      const size_t bytes = count * sizeof(keys.front());
      if (segment->fetch(get_block_key_offset(block.block_index, slot),
                         keys.data(), bytes) != bytes) {
        return segment->read_error();
      }
      for (size_t i = 0; i < count; ++i, ++slot) {
        const uint64_t key = keys[i];
        if (deleted.test(slot) || key == kInvalidKey) continue;
        const uint64_t row_pos = first_id + slot;
        if (key != row_pos) {
          rebuilt.increment(key);
        }
      }
    }
    block = header.next;
  }
  non_positional_key_counts_ = std::move(rebuilt);
  non_positional_keys_ready_ = true;
  return 0;
}

int FlatStreamerEntity::check_live_key_and_prepare(uint64_t key,
                                                   bool prepare_non_positional,
                                                   bool *found,
                                                   size_t *prepared_slot) {
  *found = false;
  *prepared_slot = NonPositionalKeyTable::kNoSlot;
  if (key == kInvalidKey) return 0;
  if (use_key_info_map_) {
    std::shared_lock<ailego::SharedMutex> key_lock(key_info_map_lock_);
    *found = key_info_map_ && key_info_map_->find(key) != key_info_map_->end();
    return 0;
  }
  if (!non_positional_keys_ready_) {
    const int status = ensure_non_positional_keys_loaded();
    if (status != 0) return status;
  }
  if (key >= vector_count()) {
    non_positional_key_counts_.find_or_prepare_insert(
        key, prepare_non_positional, found, prepared_slot);
    return 0;
  }
  if (non_positional_key_counts_.contains(key)) {
    *found = true;
    return 0;
  }
  VectorLocation location{};
  size_t key_offset = 0;
  uint32_t block_index = 0;
  uint32_t slot = 0;
  if (!locate_position(key, &location, &key_offset, &block_index, &slot)) {
    return IndexError_ReadData;
  }
  const auto segment = get_segment(location.segment_id);
  if (!segment) return IndexError_ReadData;
  DeletionMap deleted{};
  int status = FetchFlatHeader(
      segment, get_block_deletion_map_offset(block_index), deleted);
  if (status != 0) return status;
  if (!deleted.test(slot)) {
    uint64_t stored_key = kInvalidKey;
    status = FetchFlatHeader(segment, key_offset, stored_key);
    if (status != 0) return status;
    if (stored_key == key) {
      *found = true;
      return 0;
    }
  }
  if (prepare_non_positional) {
    non_positional_key_counts_.find_or_prepare_insert(
        key, /*prepare_slot=*/true, found, prepared_slot);
  }
  return 0;
}

uint64_t FlatStreamerEntity::position_for_location(
    const VectorLocation &location) const {
  ailego_assert(stored_vector_size() != 0);
  return segment_first_id_[location.segment_id] +
         (location.offset / linear_block_size()) * block_vector_count() +
         (location.offset % linear_block_size()) / stored_vector_size();
}

bool FlatStreamerEntity::block_first_position(const BlockLocation &block,
                                              uint64_t *pos) const {
  if (!pos) return false;
  std::lock_guard<std::mutex> lock(segments_mutex_);
  if (block.segment_id == 0 || block.segment_id >= segment_first_id_.size()) {
    return false;
  }
  *pos = segment_first_id_[block.segment_id] +
         uint64_t{block.block_index} * block_vector_count();
  return true;
}

void FlatStreamerEntity::copy_key_positions(
    std::unordered_map<uint64_t, uint32_t> &positions) const {
  if (!key_info_map_) return;
  positions.reserve(key_info_map_->size());
  for (const auto &[key, location] : *key_info_map_) {
    positions.emplace(key, position_for_location(location));
  }
}

bool FlatStreamerEntity::locate_position(uint64_t id, VectorLocation *location,
                                         size_t *key_offset,
                                         uint32_t *block_index,
                                         uint32_t *slot_out) const {
  if (id >= vector_count()) return false;
  std::lock_guard<std::mutex> lock(segments_mutex_);
  if (segment_first_id_.size() < 2) return false;
  const auto upper = std::upper_bound(segment_first_id_.begin() + 1,
                                      segment_first_id_.end(), id);
  const size_t segment = upper - segment_first_id_.begin() - 1;
  const uint64_t local = id - segment_first_id_[segment];
  const size_t block = local / block_vector_count();
  const uint32_t slot = local % block_vector_count();
  *location =
      VectorLocation(segment, false, get_block_vector_offset(block, slot));
  if (key_offset) *key_offset = get_block_key_offset(block, slot);
  if (block_index) *block_index = static_cast<uint32_t>(block);
  if (slot_out) *slot_out = slot;
  return true;
}

int FlatStreamerEntity::load_storage(IndexStorage::Pointer storage) {
  meta_dirty_ = false;
  int ret = this->load_linear_meta(storage);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }
  if (!linear_block_size() || !block_vector_count())
    return IndexError_InvalidFormat;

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

  size_t index_size = hd_segment->capacity();
  uint64_t next_position = 0;
  for (size_t i = 1; i <= meta_.segment_count; ++i) {
    auto segment = storage->get(
        ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, i));
    if (!segment || segment->data_size() % linear_block_size() != 0)
      return IndexError_InvalidFormat;
    index_size += segment->capacity();
    segment_first_id_.push_back(next_position);
    next_position +=
        segment->data_size() / linear_block_size() * block_vector_count();
    segments_.emplace_back(std::move(segment));
  }

  if (meta_.header.total_vector_count > next_position)
    return IndexError_InvalidFormat;

  if (use_key_info_map_) {
    for (size_t i = 0; i < linear_list_count(); ++i) {
      BlockLocation head{};
      ret = FetchFlatHeader(hd_segment, i * sizeof(head), head);
      if (ret != 0) return ret;
      ret = load_segment_keys_to_map(head);
      if (ret != 0) return ret;
    }
  }
  non_positional_key_counts_.clear();
  non_positional_keys_ready_ = (meta_.header.total_vector_count == 0);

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
  size_t index = 0;
  bool grow_segments = false;
  bool grow_first_id = false;
  {
    std::lock_guard<std::mutex> lock(segments_mutex_);
    index = segments_.size();
    grow_segments = index == segments_.capacity();
    grow_first_id = index == segment_first_id_.capacity();
  }
  const size_t next_cap = std::max(size_t{8}, index * 2);
  if (grow_segments) {
    decltype(segments_) next_segments{
        ailego::ConditionalBudgetedAllocator<IndexStorage::Segment::Pointer>{
            use_pool_budget_}};
    next_segments.reserve(next_cap);
    std::lock_guard<std::mutex> lock(segments_mutex_);
    next_segments.assign(segments_.begin(), segments_.end());
    segments_.swap(next_segments);
  }
  if (grow_first_id) {
    decltype(segment_first_id_) next_first_id{
        ailego::ConditionalBudgetedAllocator<uint64_t>{use_pool_budget_}};
    next_first_id.reserve(next_cap);
    std::lock_guard<std::mutex> lock(segments_mutex_);
    next_first_id.assign(segment_first_id_.begin(), segment_first_id_.end());
    segment_first_id_.swap(next_first_id);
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
  ++next_meta.segment_count;
  next_meta.header.linear_body_size += size;
  auto meta_segment = storage_->get(FLAT_LINEAR_META_SEG_ID);
  if (!meta_segment) return IndexError_WriteData;
  const IndexStorage::SegmentData write{0, sizeof(next_meta), &next_meta};
  if (!meta_segment->write_batch(&write, 1)) return meta_segment->write_error();

  {
    std::lock_guard<std::mutex> lock(segments_mutex_);
    const uint64_t next_position =
        index == 1 ? 0
                   : segment_first_id_.back() + segments_.back()->data_size() /
                                                    linear_block_size() *
                                                    block_vector_count();
    segment_first_id_.push_back(next_position);
    segments_.emplace_back(std::move(segment));
  }
  meta_.segment_count = next_meta.segment_count;
  meta_.header.linear_body_size = next_meta.header.linear_body_size;
  *stats_.mutable_index_size() += size;

  return 0;
}

void FlatStreamerEntity::sync_segment_first_ids(size_t from_segment) {
  std::lock_guard<std::mutex> seg_lock(segments_mutex_);
  if (segments_.size() <= 1 || from_segment >= segments_.size()) return;
  const size_t start = std::max<size_t>(from_segment, 1);
  uint64_t next_pos = segment_first_id_[start] + segments_[start]->data_size() /
                                                     linear_block_size() *
                                                     block_vector_count();
  for (size_t i = start + 1; i < segments_.size(); ++i) {
    segment_first_id_[i] = next_pos;
    next_pos +=
        segments_[i]->data_size() / linear_block_size() * block_vector_count();
  }
}

int FlatStreamerEntity::find_or_alloc_block_segment(
    size_t *cursor_segment_id, IndexStorage::Segment::Pointer *out_segment,
    size_t *out_segment_id) {
  IndexStorage::Segment::Pointer segment;
  size_t segment_id = 0;
  {
    std::lock_guard<std::mutex> seg_lock(segments_mutex_);
    for (size_t i = std::max<size_t>(*cursor_segment_id, 1);
         i < segments_.size(); ++i) {
      if (segments_[i]->padding_size() >= linear_block_size()) {
        segment_id = i;
        segment = segments_[i];
        break;
      }
    }
  }
  if (!segment) {
    int ret = this->alloc_segment();
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
    std::lock_guard<std::mutex> seg_lock(segments_mutex_);
    segment_id = segments_.size() - 1;
    segment = segments_.back();
  }
  *cursor_segment_id = segment_id;
  *out_segment = std::move(segment);
  *out_segment_id = segment_id;
  return 0;
}

int FlatStreamerEntity::alloc_block(const BlockLocation &next,
                                    BlockLocation *block) {
  size_t cursor_segment_id = is_valid_block(next) ? next.segment_id : 1;
  IndexStorage::Segment::Pointer segment;
  size_t segment_id = 0;
  int ret =
      find_or_alloc_block_segment(&cursor_segment_id, &segment, &segment_id);
  if (ailego_unlikely(ret != 0)) {
    return ret;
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
      {hd_off, sizeof(header), &header},
  };
  if (!segment->write_batch(writes, 2)) return segment->write_error();

  BlockLocation next_head;
  next_head.segment_id = segment_id;
  next_head.block_index = block_index;
  const int status = update_head_block(next_head);
  if (status != 0) {
    segment->resize(old_size);
    return status;
  }
  sync_segment_first_ids(segment_id);
  ++meta_.header.block_count;
  *block = next_head;

  return 0;
}

FlatStreamerEntity::KeyMap::node_type FlatStreamerEntity::prepare_key(
    uint64_t key) {
  if (!use_key_info_map_ || key == kInvalidKey) return {};
  bool grow_id_vec = false;
  size_t id_vec_cap = 0;
  bool grow_map = false;
  size_t map_cap = 0;
  {
    std::shared_lock<ailego::SharedMutex> lock(key_info_map_lock_);
    if (key_info_map_ && key_info_map_->find(key) != key_info_map_->end())
      return {};
    if (use_external_vector_ &&
        id_key_vector_.size() == id_key_vector_.capacity()) {
      grow_id_vec = true;
      id_vec_cap = std::max(size_t{8}, id_key_vector_.size() * 2);
    }
    if (!key_info_map_ || key_info_map_->bucket_count() == 0) {
      grow_map = true;
      map_cap = 8;
    } else {
      // Use double precision so large bucket counts (> 2^24) never lose
      // precision and strict > so filling the last bucket
      // (size + 1 == bucket_count) does not prematurely rehash.
      const double max_elements =
          std::floor(static_cast<double>(key_info_map_->bucket_count()) *
                     static_cast<double>(key_info_map_->max_load_factor()));
      if (static_cast<double>(key_info_map_->size() + 1) > max_elements) {
        grow_map = true;
        map_cap = std::max(size_t{8}, (key_info_map_->size() + 1) * 2);
      }
    }
  }

  // Perform each budgeted growth in its own scope outside key_info_map_lock_
  // so old buffers are released before allocating the next one and concurrent
  // readers are never blocked behind budget waits.
  if (grow_id_vec) {
    decltype(id_key_vector_) next_id_vec{
        ailego::ConditionalBudgetedAllocator<uint64_t>{use_pool_budget_}};
    next_id_vec.reserve(id_vec_cap);
    std::unique_lock<ailego::SharedMutex> lock(key_info_map_lock_);
    next_id_vec.assign(id_key_vector_.begin(), id_key_vector_.end());
    id_key_vector_.swap(next_id_vec);
  }
  if (grow_map) {
    auto next_map = make_key_map();
    next_map->reserve(map_cap);
    std::unique_lock<ailego::SharedMutex> lock(key_info_map_lock_);
    if (key_info_map_) {
      next_map->merge(*key_info_map_);
      key_info_map_.swap(next_map);
    } else {
      key_info_map_ = std::move(next_map);
    }
  }

  if (!scratch_key_map_) {
    scratch_key_map_.emplace(0, std::hash<uint64_t>{},
                             std::equal_to<uint64_t>{},
                             KeyMapAllocator(use_pool_budget_));
  }
  scratch_key_map_->clear();
  scratch_key_map_->emplace(key, VectorLocation{});
  return scratch_key_map_->extract(key);
}

void FlatStreamerEntity::publish_key_locked(uint64_t key,
                                            const VectorLocation &location,
                                            KeyMap::node_type &pending) {
  if (!use_key_info_map_ || key == kInvalidKey) return;
  if (pending) {
    pending.mapped() = location;
    key_info_map_->insert(std::move(pending));
    if (use_external_vector_) id_key_vector_.push_back(key);
  } else {
    auto it = key_info_map_->find(key);
    if (it != key_info_map_->end() &&
        should_replace_key_binding(key, it->second, location)) {
      it->second = location;
    }
  }
}

int FlatStreamerEntity::write_unpublished_holes(IndexStorage::Segment &segment,
                                                uint32_t block_index,
                                                uint32_t first_slot,
                                                uint32_t hole_count,
                                                size_t vec_size) const {
  if (!use_external_vector_ && vec_size > 0) {
    for (uint32_t i = 0; i < hole_count; ++i) {
      const int status = WriteZeroVector(
          segment, get_block_vector_offset(block_index, first_slot + i),
          vec_size);
      if (status != 0) return status;
    }
  }
  std::array<uint64_t, 32> invalid_keys;
  invalid_keys.fill(kInvalidKey);
  for (uint32_t written = 0; written < hole_count;) {
    const uint32_t chunk = std::min<uint32_t>(
        static_cast<uint32_t>(invalid_keys.size()), hole_count - written);
    const size_t bytes = size_t{chunk} * sizeof(uint64_t);
    const size_t key_offset =
        get_block_key_offset(block_index, first_slot + written);
    if (segment.write(key_offset, invalid_keys.data(), bytes) != bytes) {
      return segment.write_error();
    }
    written += chunk;
  }
  return 0;
}

int FlatStreamerEntity::write_target_and_header(
    IndexStorage::Segment &segment, uint32_t block_index, uint32_t slot,
    uint64_t key, const void *data, size_t size,
    const BlockHeader &header) const {
  const size_t vector_offset = get_block_vector_offset(block_index, slot);
  const size_t key_offset = get_block_key_offset(block_index, slot);
  const size_t header_offset = get_block_header_offset(block_index);
  const IndexStorage::SegmentData writes[] = {
      {vector_offset, use_external_vector_ ? 0 : size, data},
      {key_offset, sizeof(key), &key},
      {header_offset, sizeof(header), &header},
  };
  size_t first = use_external_vector_ ? 1 : 0;
  if (first == 0 && size && !data) {
    // Zero-fill an unpublished hole row using a fixed stack chunk so wide
    // vectors never require a full-row heap allocation.
    const int status = WriteZeroVector(segment, vector_offset, size);
    if (status != 0) return status;
    first = 1;
  }
  if (storage_->vec_buffer_pool()) {
    const size_t base = segment.data_offset();
    const size_t page = ailego::kVectorPageSize;
    const size_t publication_page = (base + header_offset) / page;
    const bool split_key = (base + key_offset) / page != publication_page;
    // An unpublished payload can span arbitrarily many pages. Stream it
    // before making the row visible through its block header.
    if (first == 0 && size &&
        (split_key || (base + vector_offset) / page != publication_page ||
         (base + vector_offset + size - 1) / page != publication_page)) {
      if (segment.write(vector_offset, data, size) != size)
        return segment.write_error();
      first = 1;
    }
    if (split_key) {
      if (segment.write(key_offset, &key, sizeof(key)) != sizeof(key))
        return segment.write_error();
      first = 2;
    }
  }
  if (!segment.write_batch(writes + first, 3 - first))
    return segment.write_error();
  return 0;
}

int FlatStreamerEntity::add_to_block(const BlockLocation &block, uint64_t key,
                                     const void *data, size_t size) {
  const auto segment = get_segment(block.segment_id);
  const size_t header_offset = get_block_header_offset(block.block_index);
  BlockHeader header;
  int status = FetchFlatHeader(segment, header_offset, header);
  if (status != 0) return status;
  if (header.vector_count == block_vector_count()) return IndexError_IndexFull;
  if (header.vector_count > block_vector_count())
    return IndexError_InvalidFormat;

  const bool publish_key = use_key_info_map_ && key != kInvalidKey;
  KeyMap::node_type pending =
      publish_key ? prepare_key(key) : KeyMap::node_type{};
  const uint32_t slot = header.vector_count;
  const size_t vector_offset = get_block_vector_offset(block.block_index, slot);
  ++header.vector_count;
  status = write_target_and_header(*segment, block.block_index, slot, key, data,
                                   size, header);
  if (status != 0) return status;

  std::unique_lock<ailego::SharedMutex> key_lock(key_info_map_lock_,
                                                 std::defer_lock);
  if (publish_key) {
    key_lock.lock();
    const VectorLocation loc(block.segment_id, false, vector_offset);
    publish_key_locked(key, loc, pending);
  }
  published_count_.store(++meta_.header.total_vector_count,
                         std::memory_order_release);
  return 0;
}

int FlatStreamerEntity::add_vector_with_id(uint32_t id, const void *query,
                                           uint32_t size,
                                           bool require_new) try {
  if (use_external_vector_) {
    // External payload updates belong to the source.
    const int status = add(id, query, size);
    return status == IndexError_Duplicate ? 0 : status;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (size != index_meta_.element_size()) return IndexError_Mismatch;

  const size_t start_count = vector_count();
  if (!query && id < start_count)
    return require_new ? IndexError_InvalidArgument : 0;
  const uint64_t target_key = query ? uint64_t{id} : kInvalidKey;
  size_t next_live_count = live_vector_count_.load(std::memory_order_relaxed);
  if (!use_key_info_map_ && query) {
    uint64_t old_key = kInvalidKey;
    bool old_visible = false;
    if (id < start_count) {
      int status = get_key_by_position(id, &old_key);
      if (status != 0) return status;
      DeletionMap deleted{};
      status = get_deletion_map_by_position(id, deleted);
      if (status != 0) return status;
      if (deleted.test(id % block_vector_count())) old_key = kInvalidKey;
      if (old_key == id)
        old_visible = true;
      else if (old_key != kInvalidKey) {
        bool superseded = false;
        status = is_superseded_non_positional_row(id, old_key, &superseded);
        if (status != 0) return status;
        old_visible = !superseded;
      }
    }
    if (old_key != id) {
      size_t superseded = 0;
      if (has_non_positional_rows_) {
        const int status = count_live_key(id, &superseded);
        if (status != 0) return status;
      }
      next_live_count = next_live_count - superseded - size_t{old_visible} + 1;
    }
  }
  if (id >= start_count) {
    if (id == kInvalidNodeId) return IndexError_IndexFull;
    // Pre-allocate key-map capacity and target node before mutating any block
    // or metadata so budget failures never publish intermediate holes.
    const bool publish_key = use_key_info_map_ && query != nullptr;
    KeyMap::node_type pending =
        publish_key ? prepare_key(target_key) : KeyMap::node_type{};

    const size_t block_rows = block_vector_count();
    if (block_rows == 0) return IndexError_InvalidFormat;
    BlockLocation old_head{};
    int status = FetchFlatHeader(get_segment(0), 0, old_head);
    if (status != 0) return status;

    IndexStorage::Segment::Pointer old_head_segment;
    BlockHeader old_head_header{};
    size_t old_head_free_slots = 0;
    if (is_valid_block(old_head)) {
      old_head_segment = get_segment(old_head.segment_id);
      if (!old_head_segment) return IndexError_ReadData;
      status = FetchFlatHeader(old_head_segment,
                               get_block_header_offset(old_head.block_index),
                               old_head_header);
      if (status != 0) return status;
      if (old_head_header.vector_count > block_rows) {
        return IndexError_InvalidFormat;
      }
      old_head_free_slots = block_rows - old_head_header.vector_count;
    }

    const uint64_t final_count = uint64_t{id} + 1;
    const uint64_t needed_rows = final_count - start_count;
    if (needed_rows <= old_head_free_slots) {
      const uint32_t hole_count = static_cast<uint32_t>(needed_rows - 1);
      if (hole_count > 0) {
        status = write_unpublished_holes(
            *old_head_segment, old_head.block_index,
            old_head_header.vector_count, hole_count, size);
        if (status != 0) return status;
      }
      const uint32_t target_slot = old_head_header.vector_count + hole_count;
      BlockHeader next_header = old_head_header;
      next_header.vector_count = static_cast<uint16_t>(target_slot + 1);
      status = write_target_and_header(*old_head_segment, old_head.block_index,
                                       target_slot, target_key, query, size,
                                       next_header);
      if (status != 0) return status;
      if (publish_key) {
        std::unique_lock<ailego::SharedMutex> key_lock(key_info_map_lock_);
        const VectorLocation loc(
            old_head.segment_id, false,
            get_block_vector_offset(old_head.block_index, target_slot));
        publish_key_locked(target_key, loc, pending);
      }
      meta_.header.total_vector_count = static_cast<uint32_t>(final_count);
      published_count_.store(final_count, std::memory_order_release);
      meta_dirty_ = true;
    } else {
      struct TouchedSegment {
        size_t segment_id{0};
        IndexStorage::Segment::Pointer segment{};
        size_t original_size{0};
      };
      std::array<TouchedSegment, 4> inline_touched;
      size_t inline_touched_count = 0;
      ailego::ConditionalBudgetedVector<TouchedSegment> heap_touched{
          ailego::ConditionalBudgetedAllocator<TouchedSegment>{
              use_pool_budget_}};
      size_t first_touched_seg = std::numeric_limits<size_t>::max();
      auto record_touched_segment =
          [&](size_t seg_id, const IndexStorage::Segment::Pointer &seg,
              size_t orig_size) {
            for (size_t i = 0; i < inline_touched_count; ++i) {
              if (inline_touched[i].segment_id == seg_id) return;
            }
            for (const auto &entry : heap_touched) {
              if (entry.segment_id == seg_id) return;
            }
            if (seg_id < first_touched_seg) first_touched_seg = seg_id;
            if (inline_touched_count < inline_touched.size()) {
              inline_touched[inline_touched_count++] = {seg_id, seg, orig_size};
            } else {
              heap_touched.push_back({seg_id, seg, orig_size});
            }
          };

      bool committed = false;
      const auto rollback = ailego::ScopeGuard::Make([&] {
        if (committed) return;
        for (size_t i = 0; i < inline_touched_count; ++i) {
          inline_touched[i].segment->resize(inline_touched[i].original_size);
        }
        for (const auto &entry : heap_touched) {
          entry.segment->resize(entry.original_size);
        }
        if (first_touched_seg != std::numeric_limits<size_t>::max()) {
          sync_segment_first_ids(first_touched_seg);
        }
      });

      if (old_head_free_slots > 0) {
        status = write_unpublished_holes(
            *old_head_segment, old_head.block_index,
            old_head_header.vector_count,
            static_cast<uint32_t>(old_head_free_slots), size);
        if (status != 0) return status;
      }

      uint64_t remaining = needed_rows - old_head_free_slots;
      size_t cursor_segment_id =
          is_valid_block(old_head) ? old_head.segment_id : 1;
      BlockLocation prev_block = old_head;
      uint32_t added_blocks = 0;
      VectorLocation target_location{};
      while (remaining > 0) {
        IndexStorage::Segment::Pointer seg;
        size_t seg_id = 0;
        status = find_or_alloc_block_segment(&cursor_segment_id, &seg, &seg_id);
        if (status != 0) return status;
        const size_t old_seg_size = seg->data_size();
        const size_t new_block_index = old_seg_size / linear_block_size();
        if (new_block_index == kMaxBlockId) {
          LOG_ERROR("Failed to alloc block, exceed max count %zu per segment",
                    kMaxBlockId);
          return IndexError_IndexFull;
        }
        record_touched_segment(seg_id, seg, old_seg_size);

        const uint32_t rows_in_block =
            static_cast<uint32_t>(std::min<uint64_t>(remaining, block_rows));
        const bool is_target_block = remaining <= block_rows;
        const uint32_t holes_in_block =
            is_target_block ? (rows_in_block - 1) : rows_in_block;

        DeletionMap reset_del_map{};
        const size_t del_off = get_block_deletion_map_offset(new_block_index);
        if (seg->write(del_off, &reset_del_map, sizeof(reset_del_map)) !=
            sizeof(reset_del_map)) {
          return seg->write_error();
        }
        if (holes_in_block > 0) {
          status = write_unpublished_holes(
              *seg, static_cast<uint32_t>(new_block_index), 0, holes_in_block,
              size);
          if (status != 0) return status;
        }

        BlockHeader new_header{};
        new_header.next = prev_block;
        new_header.vector_count = static_cast<uint16_t>(rows_in_block);
        new_header.column_major = false;
        if (is_target_block) {
          const uint32_t target_slot = holes_in_block;
          status = write_target_and_header(
              *seg, static_cast<uint32_t>(new_block_index), target_slot,
              target_key, query, size, new_header);
          if (status != 0) return status;
          target_location = VectorLocation(
              static_cast<uint32_t>(seg_id), false,
              get_block_vector_offset(new_block_index, target_slot));
        } else {
          const size_t hd_off = get_block_header_offset(new_block_index);
          const IndexStorage::SegmentData hd_write{hd_off, sizeof(new_header),
                                                   &new_header};
          if (!seg->write_batch(&hd_write, 1)) return seg->write_error();
        }
        sync_segment_first_ids(seg_id);

        prev_block.segment_id = static_cast<uint32_t>(seg_id);
        prev_block.block_index = static_cast<uint32_t>(new_block_index);
        ++added_blocks;
        remaining -= rows_in_block;
      }

      if (old_head_free_slots == 0) {
        status = update_head_block(prev_block);
        if (status != 0) return status;
      } else if (storage_->vec_buffer_pool()) {
        auto hd_segment = get_segment(0);
        if (!hd_segment) return IndexError_WriteData;
        BlockHeader final_old_header = old_head_header;
        final_old_header.vector_count = static_cast<uint16_t>(block_rows);
        const IndexStorage::SegmentData old_hd_write{
            get_block_header_offset(old_head.block_index),
            sizeof(final_old_header), &final_old_header};
        const IndexStorage::SegmentData head_write{0, sizeof(prev_block),
                                                   &prev_block};
        std::unique_ptr<IndexStorage::Segment::PreparedWrite> prepared_old;
        std::unique_ptr<IndexStorage::Segment::PreparedWrite> prepared_head;
        status = old_head_segment->prepare_write_batch(&old_hd_write, 1,
                                                       &prepared_old);
        if (status != 0) return status;
        status =
            hd_segment->prepare_write_batch(&head_write, 1, &prepared_head);
        if (status != 0) return status;
        prepared_old->commit();
        prepared_head->commit();
      } else {
        auto hd_segment = get_segment(0);
        if (!hd_segment) return IndexError_WriteData;
        BlockHeader final_old_header = old_head_header;
        final_old_header.vector_count = static_cast<uint16_t>(block_rows);
        const IndexStorage::SegmentData old_hd_write{
            get_block_header_offset(old_head.block_index),
            sizeof(final_old_header), &final_old_header};
        if (!old_head_segment->write_batch(&old_hd_write, 1)) {
          return old_head_segment->write_error();
        }
        const IndexStorage::SegmentData head_write{0, sizeof(prev_block),
                                                   &prev_block};
        if (!hd_segment->write_batch(&head_write, 1)) {
          const int write_err = hd_segment->write_error();
          const IndexStorage::SegmentData restore_old{
              get_block_header_offset(old_head.block_index),
              sizeof(old_head_header), &old_head_header};
          (void)old_head_segment->write_batch(&restore_old, 1);
          return write_err;
        }
      }

      committed = true;
      if (publish_key) {
        std::unique_lock<ailego::SharedMutex> key_lock(key_info_map_lock_);
        publish_key_locked(target_key, target_location, pending);
      }
      meta_.header.block_count += added_blocks;
      meta_.header.total_vector_count = static_cast<uint32_t>(final_count);
      published_count_.store(final_count, std::memory_order_release);
      meta_dirty_ = true;
    }
  } else {
    VectorLocation location{};
    size_t key_offset = 0;
    uint32_t block_index = 0;
    uint32_t slot = 0;
    if (!locate_position(id, &location, &key_offset, &block_index, &slot))
      return IndexError_ReadData;
    const auto segment = get_segment(location.segment_id);
    if (!segment) return IndexError_WriteData;
    uint64_t old_key = id;
    const bool track_non_positional_overwrite =
        !use_key_info_map_ && non_positional_keys_ready_ &&
        !non_positional_key_counts_.empty();
    if (use_key_info_map_ || overwrite_state_ ||
        track_non_positional_overwrite) {
      const int status = FetchFlatHeader(segment, key_offset, old_key);
      if (status != 0) return status;
    }
    bool decrement_old_non_positional = false;
    if (track_non_positional_overwrite && old_key != kInvalidKey &&
        old_key != id) {
      DeletionMap deleted{};
      const int status = FetchFlatHeader(
          segment, get_block_deletion_map_offset(block_index), deleted);
      if (status != 0) return status;
      decrement_old_non_positional = !deleted.test(slot);
    }
    const bool update_key_map = use_key_info_map_;
    KeyMap::node_type pending =
        update_key_map ? prepare_key(id) : KeyMap::node_type{};
    const uint64_t key = id;
    DeletionMap deleted{};
    int deletion_status = FetchFlatHeader(
        segment, get_block_deletion_map_offset(block_index), deleted);
    if (deletion_status != 0) return deletion_status;
    const bool was_deleted = deleted.test(slot);
    if (was_deleted) deleted.reset(slot);
    const IndexStorage::SegmentData writes[] = {
        {location.offset, size, query},
        {key_offset, sizeof(key), &key},
        {get_block_deletion_map_offset(block_index), sizeof(deleted), &deleted},
    };
    bool publish_started = false;
    bool publish_finished = false;
    const auto begin_publish = [&] {
      if (!overwrite_state_) return;
      std::lock_guard<std::mutex> overwrite_lock(overwrite_state_->mutex);
      overwrite_state_->active_overwrite = true;
      overwrite_state_->active_segment_id = location.segment_id;
      overwrite_state_->active_block_index = block_index;
      overwrite_state_->active_slot = slot;
      overwrite_state_->active_old_key = old_key;
      overwrite_state_->active_new_key = key;
      for (auto *r = overwrite_state_->head; r != nullptr; r = r->next) {
        r->mark_overwrite(location.segment_id, block_index, slot, old_key, key);
      }
      publish_started = true;
    };
    const auto end_publish = [&] {
      if (!overwrite_state_ || !publish_started || publish_finished) return;
      std::lock_guard<std::mutex> overwrite_lock(overwrite_state_->mutex);
      overwrite_state_->active_overwrite = false;
      publish_finished = true;
    };
    const auto finish_overwrite =
        ailego::ScopeGuard::Make([&] { end_publish(); });
    // Complete page admission before entering overwrite publication so
    // preparation stalls or failures never reject concurrent reads, and keep
    // key_info_map_lock_ out of storage I/O.
    if (!WriteSegmentBatchStaged(segment.get(), writes, was_deleted ? 3 : 2,
                                 begin_publish)) {
      return segment->write_error();
    }
    meta_dirty_ = true;
    if (decrement_old_non_positional) {
      non_positional_key_counts_.decrement(old_key);
    }
    if (update_key_map) {
      std::unique_lock<ailego::SharedMutex> key_lock(key_info_map_lock_);
      if (old_key != kInvalidKey && old_key != key && key_info_map_) {
        const auto mapped = key_info_map_->find(old_key);
        if (mapped != key_info_map_->end() && mapped->second == location)
          key_info_map_->erase(mapped);
      }
      publish_key_locked(key, location, pending);
      end_publish();
    }
  }
  if (!use_key_info_map_)
    live_vector_count_.store(next_live_count, std::memory_order_release);
  ++*stats_.mutable_added_count();
  stats_.set_revision_id(meta_.revision_id + 1);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

}  // namespace core
}  // namespace zvec
