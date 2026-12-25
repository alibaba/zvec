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
#include <string>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "utility/ordinal_access_holder.h"
#include "utility/temporary_buffer_storage.h"
#include "vector_mean.h"

namespace zvec::core {

// Reserve the input, optional batch priors and all worker rows together.
// Once the input fills the cache, opening another store for each iteration
// could fail even when enough pages can be evicted for the actual rows.
class PagedKmeansWorkspace {
 public:
  using Scratch = ailego::BudgetedVector<uint8_t>;

  int init(const std::string &path, size_t staged_count, size_t width,
           size_t priors, size_t shards, size_t accumulator_bytes,
           const std::string &default_path = {}) {
    if (!width || !shards) return IndexError_InvalidArgument;
    if (staged_count > SIZE_MAX / width || priors > SIZE_MAX - shards ||
        accumulator_bytes > SIZE_MAX - sizeof(size_t))
      return IndexError_Overflow;
    const size_t stride = sizeof(size_t) + accumulator_bytes;
    const size_t input_bytes = staged_count * width;
    if (priors + shards > (SIZE_MAX - input_bytes) / stride)
      return IndexError_Overflow;
    const size_t total = input_bytes + (priors + shards) * stride;
    if (total > static_cast<size_t>(INT64_MAX)) return IndexError_Overflow;
    // Small jobs need less memory than a scratch file's fixed overhead.
    if (path.empty() &&
        total <= TemporaryBufferStorage::EstimatedOverheadBytes(total)) {
      resident_.resize(total);
    } else {
      int ret = TemporaryBufferStorage::CreateWithDefault(
          path.empty() ? default_path : path, "zvec-kmeans", total, &storage_);
      if (ret != 0) return ret;
    }
    source_holder_.reset();
    ordinal_source_ = nullptr;
    extra_resident_.clear();
    extra_resident_.shrink_to_fit();
    extra_segment_.reset();
    width_ = width;
    staged_count_ = staged_count;
    logical_count_ = staged_count;
    stride_ = stride;
    priors_ = priors;
    base_shards_ = shards;
    shards_ = shards;
    extra_generation_ = 0;
    return 0;
  }

  // Provision additional worker shards without disturbing already-staged input
  // or the minimum single-worker layout. Uses non-reclaiming admission in
  // resident mode so optional parallelism never triggers capacity waits.
  int add_optional_shards(size_t extra_shards) {
    if (extra_shards == 0) return 0;
    if (extra_shards > SIZE_MAX - base_shards_ ||
        priors_ > SIZE_MAX - (base_shards_ + extra_shards) ||
        extra_shards > SIZE_MAX / stride_)
      return IndexError_Overflow;
    const size_t extra_bytes = extra_shards * stride_;
    if (extra_bytes > static_cast<size_t>(INT64_MAX))
      return IndexError_Overflow;
    drop_optional_shards();
    if (storage_) {
      const std::string seg_id =
          "extra_shards_" + std::to_string(extra_generation_++);
      int ret = storage_->storage()->append(seg_id, extra_bytes);
      if (ret != 0) return ret;
      extra_segment_ = storage_->storage()->get(seg_id);
      if (!extra_segment_) return IndexError_ReadData;
    } else {
      try {
        extra_resident_.resize(extra_bytes);
      } catch (const std::bad_alloc &) {
        extra_resident_.clear();
        extra_resident_.shrink_to_fit();
        return IndexError_NoMemory;
      }
    }
    shards_ = base_shards_ + extra_shards;
    return 0;
  }

  void drop_optional_shards() {
    extra_resident_.clear();
    extra_resident_.shrink_to_fit();
    extra_segment_.reset();
    shards_ = base_shards_;
  }

  // Bind an ordinal-readable source directly without staging input_bytes into
  // the temporary file. Retains a strong reference to keep the source alive.
  int bind_ordinal_input(IndexHolder::Pointer source_holder,
                         OrdinalAccessHolder *ordinal_source, size_t count) {
    if (!source_holder || !ordinal_source || !count || staged_count_ != 0) {
      return IndexError_InvalidArgument;
    }
    source_holder_ = std::move(source_holder);
    ordinal_source_ = ordinal_source;
    logical_count_ = count;
    return 0;
  }

  // Consume a possibly fallible, single-pass holder in iteration order.
  int stage(IndexHolder *holder) {
    IndexHolder::Iterator::Pointer it;
    int ret = CreateHolderIterator(holder, &it);
    if (ret != 0) return ret;
    size_t loaded = 0;
    for (; it->is_valid(); it->next()) {
      if (int error = it->status()) return error;
      if (loaded == staged_count_) return IndexError_Mismatch;
      const void *row = it->data();
      if (int error = it->status()) return error;
      if (!row) return IndexError_ReadData;
      ret = store(loaded * width_, row, width_);
      if (ret != 0) return ret;
      ++loaded;
    }
    if (int error = it->status()) return error;
    if (loaded != staged_count_) return IndexError_Mismatch;
    it.reset();
    return storage_ ? storage_->flush() : 0;
  }

  size_t feature_count() const {
    return logical_count_;
  }

  size_t staged_feature_count() const {
    return staged_count_;
  }

  bool uses_ordinal_input() const {
    return ordinal_source_ != nullptr;
  }

  bool is_resident() const {
    return !storage_;
  }

  int create_feature_reader(OrdinalAccessHolder::Reader::Pointer *out) const {
    if (!out) return IndexError_InvalidArgument;
    out->reset();
    if (!ordinal_source_) return 0;
    const int ret = ordinal_source_->create_ordinal_reader(out);
    if (ret != 0) return ret;
    return *out ? 0 : IndexError_Runtime;
  }

  int read_feature(size_t i, OrdinalAccessHolder::Reader *reader,
                   ailego::BudgetedAlignedBuffer *scratch,
                   const void **row) const {
    if (i >= logical_count_) return IndexError_InvalidArgument;
    if (ordinal_source_) {
      if (!reader) return IndexError_InvalidArgument;
      uint64_t ignored_key = 0;
      const void *src = nullptr;
      const int ret = reader->read(i, &ignored_key, &src);
      if (ret != 0) return ret;
      if (!src) return IndexError_ReadData;
      if (reinterpret_cast<uintptr_t>(src) % 64 == 0) {
        *row = src;
        return 0;
      }
      scratch->resize(width_, 64);
      std::memcpy(scratch->data(), src, width_);
      *row = scratch->data();
      return 0;
    }
    scratch->resize(width_, 64);
    int ret = load(i * width_, scratch->data(), width_);
    if (ret == 0) *row = scratch->data();
    return ret;
  }

  // Workers own disjoint (worker, centroid) rows until the reduction.
  // Batch priors remain unchanged across iterations.
  int clear_shards() {
    // Extra worker lanes may already have used the remaining headroom.
    // The zero page is read-only and shared across workspaces.
    static constexpr uint8_t zeros[4096]{};
    auto zero_range = [&](size_t pos, size_t left, bool extra) -> int {
      while (left != 0) {
        const size_t len = std::min(sizeof(zeros), left);
        int ret = extra ? store_extra(pos, zeros, len) : store(pos, zeros, len);
        if (ret != 0) return ret;
        pos += len;
        left -= len;
      }
      return 0;
    };
    int ret = zero_range(offset(priors_), base_shards_ * stride_, false);
    if (ret != 0) return ret;
    if (shards_ > base_shards_) {
      ret = zero_range(0, (shards_ - base_shards_) * stride_, true);
    }
    return ret;
  }

  size_t shard(size_t i) const {
    return priors_ + i;
  }

  template <typename Buffer>
  int read(size_t row, VectorMean &mean, Buffer &scratch) const {
    auto state = mean.state();
    if (row >= priors_ + shards_ || state.bytes != stride_ - sizeof(size_t))
      return IndexError_InvalidArgument;
    scratch.resize(stride_);
    int ret = row < priors_ + base_shards_
                  ? load(offset(row), scratch.data(), stride_)
                  : load_extra((row - priors_ - base_shards_) * stride_,
                               scratch.data(), stride_);
    if (ret != 0) return ret;
    std::memcpy(&state.count, scratch.data(), sizeof(size_t));
    std::memcpy(state.data, scratch.data() + sizeof(size_t), state.bytes);
    return 0;
  }

  template <typename Buffer>
  int write(size_t row, VectorMean &mean, Buffer &scratch) {
    auto state = mean.state();
    if (row >= priors_ + shards_ || state.bytes != stride_ - sizeof(size_t))
      return IndexError_InvalidArgument;
    scratch.resize(stride_);
    std::memcpy(scratch.data(), &state.count, sizeof(size_t));
    std::memcpy(scratch.data() + sizeof(size_t), state.data, state.bytes);
    return row < priors_ + base_shards_
               ? store(offset(row), scratch.data(), stride_)
               : store_extra((row - priors_ - base_shards_) * stride_,
                             scratch.data(), stride_);
  }

 private:
  int load(size_t pos, void *out, size_t len) const {
    if (storage_) return storage_->read(pos, out, len);
    std::memcpy(out, resident_.data() + pos, len);
    return 0;
  }

  int store(size_t pos, const void *data, size_t len) {
    if (storage_) return storage_->write(pos, data, len);
    std::memcpy(resident_.data() + pos, data, len);
    return 0;
  }

  int load_extra(size_t pos, void *out, size_t len) const {
    if (extra_segment_) {
      if (len == 0 || extra_segment_->fetch(pos, out, len) == len) return 0;
      return extra_segment_->read_error();
    }
    std::memcpy(out, extra_resident_.data() + pos, len);
    return 0;
  }

  int store_extra(size_t pos, const void *data, size_t len) {
    if (extra_segment_) {
      if (len == 0 || extra_segment_->write(pos, data, len) == len) return 0;
      return extra_segment_->write_error();
    }
    std::memcpy(extra_resident_.data() + pos, data, len);
    return 0;
  }

  size_t offset(size_t row) const {
    return staged_count_ * width_ + row * stride_;
  }

  IndexHolder::Pointer source_holder_;
  OrdinalAccessHolder *ordinal_source_{nullptr};
  Scratch resident_;
  ailego::OptionalBudgetedVector<uint8_t> extra_resident_;
  TemporaryBufferStorage::Pointer storage_;
  IndexStorage::Segment::Pointer extra_segment_;
  size_t width_{0};
  size_t staged_count_{0};
  size_t logical_count_{0};
  size_t stride_{0};
  size_t priors_{0};
  size_t base_shards_{0};
  size_t shards_{0};
  size_t extra_generation_{0};
};

}  // namespace zvec::core
