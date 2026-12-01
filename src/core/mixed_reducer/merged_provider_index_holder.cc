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

#include "merged_provider_index_holder.h"
#include <algorithm>
#include <array>
#include <limits>
#include <new>
#include <utility>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_error.h>
#include "utility/paged_build_buffer.h"

namespace zvec {
namespace core {

namespace {

constexpr size_t kBitsPerWord = sizeof(uint64_t) * 8;

void AppendBit(ailego::BudgetedVector<uint64_t> *bits, size_t ordinal,
               bool value) {
  if (ordinal % kBitsPerWord == 0) {
    bits->push_back(0);
  }
  if (value) {
    bits->back() |= uint64_t{1} << (ordinal % kBitsPerWord);
  }
}

int RetainProviderData(const IndexProvider::Pointer &provider,
                       std::shared_ptr<const void> *lifetime) {
  auto *stable = dynamic_cast<StableVectorHolder *>(provider.get());
  if (!stable) return IndexError_NotImplemented;
  int ret = stable->retain_stable_data(lifetime);
  if (ret == 0 && !*lifetime) return IndexError_Runtime;
  return ret;
}

}  // namespace

class MergedProviderIndexHolder::Iterator final : public IndexHolder::Iterator {
 public:
  explicit Iterator(MergedProviderIndexHolder *owner) : owner_(owner) {
    this->seek_to_kept();
  }

  const void *data() const override try {
    // Consumers may read one record more than once before next(). Keep the
    // failure placeholder stable too, even though fail() invalidates us.
    if (data_prepared_) {
      return data_;
    }
    if (!this->is_valid()) {
      return nullptr;
    }
    if (owner_->canceled()) {
      return this->fail(IndexError_Canceled, "Read vector canceled");
    }

    const auto &source = owner_->sources_[source_index_];
    const void *source_data = source_iter_->data();
    if (source_iter_->status() != 0) {
      return this->fail(source_iter_->status(), "Failed to read source vector");
    }
    if (source_data == nullptr) {
      return this->fail(IndexError_Runtime,
                        "Source provider returned a null vector");
    }

    if (!source.need_revert) {
      data_ = source_data;
      data_prepared_ = true;
      return data_;
    }

    ailego::ReserveStringCapacity(revert_buffer_, revert_memory_,
                                  owner_->element_size());
    revert_buffer_.clear();
    int ret = source.quantizer
                  ? source.quantizer->dequantize(
                        source_data, source.provider_meta, &revert_buffer_)
                  : source.reformer->revert(source_data, source.provider_meta,
                                            &revert_buffer_);
    if (ret != 0) {
      return this->fail(ret, "Failed to revert source vector");
    }
    if (revert_buffer_.size() != owner_->element_size()) {
      return this->fail(IndexError_Mismatch,
                        "Reverted vector size does not match output meta");
    }

    data_ = revert_buffer_.data();
    data_prepared_ = true;
    return data_;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory, "Failed to allocate decoded vector");
  }

  bool is_valid() const override {
    if (this->status() != 0 || source_index_ >= owner_->sources_.size() ||
        !source_iter_) {
      return false;
    }
    const bool valid = source_iter_->is_valid();
    return this->status() == 0 && valid;
  }

  int status() const override {
    if (source_iter_) {
      owner_->set_status(source_iter_->status());
    }
    return owner_->status();
  }

  uint64_t key() const override {
    return output_key_;
  }

  void next() override {
    if (!this->is_valid()) {
      return;
    }
    source_iter_->next();
    ++source_ordinal_;
    ++output_key_;
    data_ = nullptr;
    data_prepared_ = false;
    revert_buffer_.clear();
    this->seek_to_kept();
  }

 private:
  void seek_to_kept() {
    while (owner_->status() == 0 && source_index_ < owner_->sources_.size()) {
      if (owner_->canceled()) {
        owner_->set_status(IndexError_Canceled);
        return;
      }

      const auto &source = owner_->sources_[source_index_];
      if (!source_iter_) {
        source_provider_ = owner_->acquire_provider(source_index_, true);
        if (!source_provider_) {
          return;
        }
        source_iter_ = source_provider_->create_iterator();
        source_ordinal_ = 0;
        if (!source_iter_) {
          LOG_ERROR("Failed to create source provider iterator, source=%zu",
                    source_index_);
          source_provider_.reset();
          owner_->set_status(IndexError_Runtime);
          return;
        }
      }

      while (source_iter_->is_valid()) {
        if (this->status() != 0) {
          return;
        }
        if (source_ordinal_ >= source.iterated_count) {
          LOG_ERROR(
              "Source provider iteration grew after filter planning, "
              "source=%zu",
              source_index_);
          owner_->set_status(IndexError_Mismatch);
          return;
        }
        if (owner_->keep(source_index_, source_ordinal_)) {
          return;
        }
        source_iter_->next();
        ++source_ordinal_;
      }

      if (this->status() != 0) {
        return;
      }
      if (source_ordinal_ != source.iterated_count) {
        LOG_ERROR(
            "Source provider iteration changed after filter planning, "
            "source=%zu expected=%zu actual=%zu",
            source_index_, source.iterated_count, source_ordinal_);
        owner_->set_status(IndexError_Mismatch);
        return;
      }
      source_iter_.reset();
      source_provider_.reset();
      ++source_index_;
    }
  }

  const void *fail(int status, const char *message) const {
    LOG_ERROR("%s, source=%zu ordinal=%zu ret=%d", message, source_index_,
              source_ordinal_, status);
    owner_->set_status(status);

    // Existing IndexHolder consumers expect a valid pointer after data(). Give
    // them one safe value for the current call; the shared status makes all
    // subsequent is_valid() checks false and the reducer returns the error.
    try {
      ailego::ReserveStringCapacity(revert_buffer_, revert_memory_,
                                    owner_->element_size());
      revert_buffer_.assign(owner_->element_size(), 0);
      data_ = revert_buffer_.data();
    } catch (const std::bad_alloc &) {
      data_ = nullptr;
    }
    data_prepared_ = true;
    return data_;
  }

  MergedProviderIndexHolder *owner_{nullptr};
  size_t source_index_{0};
  size_t source_ordinal_{0};
  uint64_t output_key_{0};
  IndexProvider::Pointer source_provider_{};
  IndexHolder::Iterator::Pointer source_iter_{};
  mutable ailego::MemoryReservation revert_memory_;
  mutable std::string revert_buffer_{};
  mutable const void *data_{nullptr};
  mutable bool data_prepared_{false};
};

struct MergedProviderIndexHolder::OrdinalMap {
  PagedBuildBuffer keys;
  PagedBuildBuffer vectors;
  bool spooled{false};
  ailego::BudgetedVector<size_t> source_ends;
};

int MergedProviderIndexHolder::prepare_ordinal_map() {
  std::lock_guard<std::mutex> lock(ordinal_mutex_);
  if (status() != 0) return status();
  if (ordinal_map_) return 0;
  auto fail = [this](int error) {
    set_status(error);
    return error;
  };
  if (count() > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
    return fail(IndexError_Overflow);
  auto map = std::make_shared<OrdinalMap>();
  int ret = map->keys.init(count() * sizeof(uint64_t), 64 * 1024);
  if (ret != 0) return fail(ret);
  map->source_ends.reserve(sources_.size());
  std::array<uint64_t, 8192> batch{};
  size_t total = 0, buffered = 0, written = 0;
  auto flush = [&]() {
    const size_t bytes = buffered * sizeof(uint64_t);
    const int error = map->keys.write(written, batch.data(), bytes);
    written += bytes;
    buffered = 0;
    return error;
  };
  for (size_t source_index = 0; source_index < sources_.size();
       ++source_index) {
    auto provider = acquire_provider(source_index, true);
    if (!provider) return status();
    auto iter = provider->create_iterator();
    if (!iter) return fail(IndexError_Runtime);
    const auto &source = sources_[source_index];
    size_t ordinal = 0;
    for (; iter->is_valid(); iter->next(), ++ordinal) {
      if (iter->status() != 0) return fail(iter->status());
      if (canceled()) return fail(IndexError_Canceled);
      if (ordinal >= source.iterated_count) return fail(IndexError_Mismatch);
      if (keep(source_index, ordinal)) {
        const uint64_t key = iter->key();
        if (iter->status() != 0) return fail(iter->status());
        if (total >= count()) return fail(IndexError_Mismatch);
        batch[buffered++] = key;
        ++total;
        if (buffered == batch.size()) {
          ret = flush();
          if (ret != 0) return fail(ret);
        }
      }
    }
    if (iter->status() != 0) return fail(iter->status());
    if (ordinal != source.iterated_count) return fail(IndexError_Mismatch);
    map->source_ends.push_back(total);
  }
  if (total != count()) return fail(IndexError_Mismatch);
  ret = flush();
  if (ret != 0) return fail(ret);
  if (spool_vectors_) {
    // Source postings may be transposed and ordered differently from keys.
    // Reading them by key on every build pass repeatedly reads whole spans.
    // Decode once using the ordinary iterator, preserving its filter/error
    // contract, and keep the sole rebuild copy in the existing pageable pool.
    if (!ailego::MemoryLimitPool::get_instance().capacity())
      return fail(IndexError_InvalidArgument);
    if (count() > std::numeric_limits<size_t>::max() / element_size())
      return fail(IndexError_Overflow);
    // Tiny snapshots do not justify a writable page table. Use the existing
    // bounded, precharged inline path; larger snapshots remain pageable.
    ret = map->vectors.init(count() * element_size(), 64 * 1024);
    if (ret != 0) return fail(ret);
    Iterator iter(this);
    size_t ordinal = 0;
    for (; iter.is_valid(); iter.next(), ++ordinal) {
      if (ordinal >= count()) return fail(IndexError_Mismatch);
      const void *data = iter.data();
      if (iter.status() != 0) return fail(iter.status());
      if (!data) return fail(IndexError_ReadData);
      ret = map->vectors.write(ordinal * element_size(), data, element_size());
      if (ret != 0) return fail(ret);
    }
    if (iter.status() != 0) return fail(iter.status());
    if (ordinal != count()) return fail(IndexError_Mismatch);
    map->spooled = true;
  }
  // Publish only after the entire map and optional spool are valid.
  // Readers never mutate either one.
  ordinal_map_ = std::move(map);
  return 0;
}

class MergedProviderIndexHolder::OrdinalReader final
    : public OrdinalAccessHolder::Reader {
 public:
  explicit OrdinalReader(MergedProviderIndexHolder *owner)
      : owner_(owner), map_(owner->ordinal_map_) {}

  ~OrdinalReader() override {
    reset();
  }

  int read(size_t ordinal, uint64_t *key, const void **data) override {
    // The previous vector is only valid until this call, including failed
    // reads. Release source pins/owned blocks before requesting another;
    // spooled readers reuse their own single, charged row workspace.
    block_ = {};
    if (data) {
      *data = nullptr;
    }
    if (!key || !data) {
      return IndexError_InvalidArgument;
    }
    if (ordinal >= map_->keys.size() / sizeof(uint64_t)) {
      return IndexError_OutOfRange;
    }
    if (owner_->status() != 0) {
      return owner_->status();
    }
    if (owner_->canceled()) {
      return fail(IndexError_Canceled);
    }
    if (map_->spooled) {
      try {
        scratch_.reserve(owner_->element_size());
        scratch_.value.resize(owner_->element_size());
        const int ret =
            map_->vectors.read(ordinal * owner_->element_size(),
                               scratch_.value.data(), owner_->element_size());
        if (ret != 0) return fail(ret);
        *key = ordinal;
        *data = scratch_.value.data();
        return 0;
      } catch (const std::bad_alloc &) {
        return fail(IndexError_NoMemory);
      }
    }
    const size_t source_index =
        std::upper_bound(map_->source_ends.begin(), map_->source_ends.end(),
                         ordinal) -
        map_->source_ends.begin();
    if (!provider_ || source_index != source_index_) {
      // Drop the old provider before acquiring another: never retain all
      // source-specific buffers just to enable random reads.
      reset();
      provider_ = owner_->acquire_provider(source_index, true);
      if (!provider_) {
        return owner_->status();
      }
      source_index_ = source_index;
    }
    uint64_t source_key = 0;
    int ret = map_->keys.read(ordinal * sizeof(source_key), &source_key,
                              sizeof(source_key));
    if (ret != 0) return fail(ret);
    ret = provider_->get_vector(source_key, block_);
    if (ret == IndexError_NotImplemented) {
      // Preserve compatibility with providers that only expose raw pointers.
      block_ = {};
      *data = provider_->get_vector(source_key);
    } else if (ret != 0) {
      return fail(ret);
    } else {
      if (block_.type_ == IndexStorage::MemoryBlock::MBT_HEAP_SCRATCH &&
          block_.scratch_size_ < owner_->element_size()) {
        return fail(IndexError_Mismatch);
      }
      *data = block_.data();
    }
    if (!*data) {
      return fail(IndexError_Runtime);
    }
    *key = ordinal;  // Same dense rewritten key as the merged iterator.
    return 0;
  }

  void reset() override {
    // MemoryBlock can reference a handle owned by the provider.
    block_ = {};
    provider_.reset();
    std::string().swap(scratch_.value);
    scratch_.memory.retain_at_most(0);
  }

 private:
  int fail(int status) {
    block_ = {};
    std::string().swap(scratch_.value);
    scratch_.memory.retain_at_most(0);
    owner_->set_status(status);
    return status;
  }

  MergedProviderIndexHolder *owner_;
  std::shared_ptr<const OrdinalMap> map_;
  IndexProvider::Pointer provider_{};
  IndexStorage::MemoryBlock block_{};
  ailego::BudgetedStringWorkspace scratch_;
  size_t source_index_{0};
};

class MergedProviderIndexHolder::SpoolIterator final
    : public IndexHolder::Iterator {
 public:
  explicit SpoolIterator(MergedProviderIndexHolder *owner)
      : owner_(owner), reader_(owner) {}

  const void *data() const override {
    prepare();
    return data_;
  }
  uint64_t key() const override {
    prepare();
    return key_;
  }
  bool is_valid() const override {
    return ordinal_ < owner_->count() && status() == 0;
  }
  int status() const override {
    return owner_->status();
  }
  void next() override {
    if (!is_valid()) return;
    ++ordinal_;
    prepared_ = false;
    data_ = nullptr;
  }

 private:
  void prepare() const {
    if (prepared_ || !is_valid()) return;
    prepared_ = true;
    if (reader_.read(ordinal_, &key_, &data_) != 0) data_ = nullptr;
  }
  MergedProviderIndexHolder *owner_;
  mutable OrdinalReader reader_;
  size_t ordinal_{0};
  mutable bool prepared_{false};
  mutable uint64_t key_{std::numeric_limits<uint64_t>::max()};
  mutable const void *data_{nullptr};
};

int MergedProviderIndexHolder::create_ordinal_reader(
    OrdinalAccessHolder::Reader::Pointer *reader) try {
  if (!reader || !initialized_) {
    return IndexError_InvalidArgument;
  }
  if (status() != 0) {
    return status();
  }
  // Borrowed reverted vectors still use the materialized builder path.
  // A spool has already decoded them through the ordinary iterator.
  for (const auto &source : sources_) {
    if (source.need_revert && !spool_vectors_) {
      return IndexError_NotImplemented;
    }
  }
  if (canceled()) {
    set_status(IndexError_Canceled);
    return status();
  }
  int ret = prepare_ordinal_map();
  if (ret != 0) return ret;
  std::unique_ptr<OrdinalReader> result(new (std::nothrow) OrdinalReader(this));
  if (!result) {
    return IndexError_NoMemory;
  }
  *reader = std::move(result);
  return 0;
} catch (const std::bad_alloc &) {
  set_status(IndexError_NoMemory);
  return status();
} catch (const std::exception &) {
  set_status(IndexError_Runtime);
  return status();
}

int MergedProviderIndexHolder::retain_stable_data(
    std::shared_ptr<const void> *lifetime) {
  if (!lifetime || !initialized_) return IndexError_InvalidArgument;
  if (status() != 0) return status();
  // Spool iterators reuse one row. Retaining source owners cannot extend
  // the lifetime of the bytes returned by these iterators.
  if (spool_vectors_) return IndexError_NotImplemented;
  for (const auto &source : sources_) {
    if (source.need_revert) return IndexError_NotImplemented;
  }
  auto owners =
      std::make_shared<ailego::BudgetedVector<std::shared_ptr<const void>>>();
  owners->reserve(sources_.size());
  for (size_t i = 0; i < sources_.size(); ++i) {
    if (canceled()) {
      set_status(IndexError_Canceled);
      return status();
    }
    auto provider = acquire_provider(i, true);
    if (!provider) return status();
    std::shared_ptr<const void> owner;
    int ret = RetainProviderData(provider, &owner);
    if (ret == IndexError_NotImplemented) return ret;
    if (ret != 0) {
      set_status(ret);
      return status();
    }
    owners->emplace_back(std::move(owner));
  }
  if (canceled()) {
    set_status(IndexError_Canceled);
    return status();
  }
  *lifetime = std::move(owners);
  return 0;
}

MergedProviderIndexHolder::MergedProviderIndexHolder(
    IndexQueryMeta output_meta, std::vector<Source> sources,
    ailego::MemoryReservation source_memory, bool spool_vectors)
    : output_meta_(output_meta),
      source_memory_(std::move(source_memory)),
      spool_vectors_(spool_vectors) {
  // Reducers reserve before constructing the directory; direct callers hand
  // over a caller-owned vector, whose capacity becomes ours at this boundary.
  if (!source_memory_.bytes())
    source_memory_.add_array(sources.capacity(), sizeof(Source));
  sources_ = std::move(sources);
}

int MergedProviderIndexHolder::init(const IndexFilter &filter,
                                    std::atomic<bool> *stop_flag) try {
  if (status() != 0) return status();
  if (initialized_) {
    return IndexError_Logic;
  }
  if (output_meta_.meta_type() != IndexMeta::MetaType::MT_DENSE ||
      output_meta_.data_type() == IndexMeta::DataType::DT_UNDEFINED ||
      output_meta_.dimension() == 0 || output_meta_.element_size() == 0) {
    return IndexError_InvalidArgument;
  }

  stop_flag_ = stop_flag;
  has_filter_ = filter.is_valid();
  uint64_t logical_id_base = 0;
  bool can_borrow_all = spool_vectors_ && !sources_.empty();

  for (size_t source_index = 0; source_index < sources_.size();
       ++source_index) {
    auto &source = sources_[source_index];
    if (!source.owner ||
        (source.need_revert && !source.reformer && !source.quantizer)) {
      this->set_status(IndexError_InvalidArgument);
      return this->status();
    }
    if (source.quantizer &&
        static_cast<int64_t>(source.quantizer->dim()) !=
            static_cast<int64_t>(output_meta_.dimension())) {
      this->set_status(IndexError_Mismatch);
      return this->status();
    }

    auto provider = this->acquire_provider(source_index, false);
    if (!provider) {
      return this->status();
    }
    // Borrow mapped rows when every source keeps its original bytes stable.
    // Passing a one-row spool to a builder that needs stable addresses would
    // force it to copy the entire dataset back into resident memory.
    if (can_borrow_all) {
      std::shared_ptr<const void> lifetime;
      const int ret = source.need_revert
                          ? IndexError_NotImplemented
                          : RetainProviderData(provider, &lifetime);
      if (ret != 0 && ret != IndexError_NotImplemented) {
        set_status(ret);
        return ret;
      }
      can_borrow_all = ret == 0;
    }
    source.provider_count = provider->count();
    if (source.provider_count >
        std::numeric_limits<uint64_t>::max() - logical_id_base) {
      this->set_status(IndexError_Overflow);
      return this->status();
    }

    source.logical_id_base = logical_id_base;
    source.keep_bits.clear();
    if (has_filter_) {
      const size_t provider_count = source.provider_count;
      source.keep_bits.reserve(provider_count / kBitsPerWord +
                               (provider_count % kBitsPerWord != 0));
    }

    auto iter = provider->create_iterator();
    if (!iter) {
      LOG_ERROR("Failed to create source provider iterator, source=%zu",
                source_index);
      this->set_status(IndexError_Runtime);
      return this->status();
    }

    size_t ordinal = 0;
    bool data_validated = false;
    for (; iter->is_valid(); iter->next(), ++ordinal) {
      if (iter->status() != 0) {
        this->set_status(iter->status());
        return this->status();
      }
      if (this->canceled()) {
        this->set_status(IndexError_Canceled);
        return this->status();
      }
      const uint64_t key = iter->key();
      if (iter->status() != 0) {
        this->set_status(iter->status());
        return this->status();
      }
      if (key > std::numeric_limits<uint64_t>::max() - source.logical_id_base) {
        this->set_status(IndexError_Overflow);
        return this->status();
      }

      bool keep_item = !has_filter_ || !filter(source.logical_id_base + key);
      if (has_filter_) {
        AppendBit(&source.keep_bits, ordinal, keep_item);
      }
      if (keep_item) {
        if (!data_validated) {
          const void *source_data = iter->data();
          if (iter->status() != 0) {
            this->set_status(iter->status());
            return this->status();
          }
          if (source_data == nullptr) {
            LOG_ERROR("Source provider returned a null vector, source=%zu",
                      source_index);
            this->set_status(IndexError_Runtime);
            return this->status();
          }
          if (source.need_revert) {
            ailego::BudgetedStringWorkspace decoded;
            decoded.reserve(element_size());
            auto &reverted = decoded.value;
            int ret = source.quantizer
                          ? source.quantizer->dequantize(
                                source_data, source.provider_meta, &reverted)
                          : source.reformer->revert(
                                source_data, source.provider_meta, &reverted);
            if (ret != 0) {
              LOG_ERROR("Failed to decode source vector, source=%zu ret=%d",
                        source_index, ret);
              this->set_status(ret);
              return this->status();
            }
            if (reverted.size() != this->element_size()) {
              LOG_ERROR(
                  "Reverted vector size does not match output meta, "
                  "source=%zu expected=%zu actual=%zu",
                  source_index, this->element_size(), reverted.size());
              this->set_status(IndexError_Mismatch);
              return this->status();
            }
          }
          data_validated = true;
        }
        if (count_ == std::numeric_limits<size_t>::max()) {
          this->set_status(IndexError_Overflow);
          return this->status();
        }
        ++count_;
      } else {
        ++filtered_count_;
      }
    }
    if (iter->status() != 0) {
      this->set_status(iter->status());
      return this->status();
    }
    source.iterated_count = ordinal;
    logical_id_base += source.provider_count;
  }

  if (can_borrow_all) spool_vectors_ = false;
  initialized_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  set_status(IndexError_NoMemory);
  return status();
}

size_t MergedProviderIndexHolder::count() const {
  return count_;
}

size_t MergedProviderIndexHolder::dimension() const {
  return output_meta_.dimension();
}

IndexMeta::DataType MergedProviderIndexHolder::data_type() const {
  return output_meta_.data_type();
}

size_t MergedProviderIndexHolder::element_size() const {
  return output_meta_.element_size();
}

bool MergedProviderIndexHolder::multipass() const {
  return true;
}

IndexHolder::Iterator::Pointer
MergedProviderIndexHolder::create_iterator() try {
  if (!initialized_ || this->status() != 0) {
    return IndexHolder::Iterator::Pointer();
  }
  if (spool_vectors_) {
    if (prepare_ordinal_map() != 0) return nullptr;
    auto result =
        IndexHolder::Iterator::Pointer(new (std::nothrow) SpoolIterator(this));
    if (!result) set_status(IndexError_NoMemory);
    return result;
  }
  auto result =
      IndexHolder::Iterator::Pointer(new (std::nothrow) Iterator(this));
  if (!result) set_status(IndexError_NoMemory);
  return result;
} catch (const std::bad_alloc &) {
  set_status(IndexError_NoMemory);
  return nullptr;
}

size_t MergedProviderIndexHolder::filtered_count() const {
  return filtered_count_;
}

int MergedProviderIndexHolder::status() const {
  return status_.load(std::memory_order_relaxed);
}

void MergedProviderIndexHolder::set_stop_flag(std::atomic<bool> *stop_flag) {
  stop_flag_ = stop_flag;
}

IndexProvider::Pointer MergedProviderIndexHolder::acquire_provider(
    size_t source_index, bool validate_planned_count) {
  if (source_index >= sources_.size()) {
    this->set_status(IndexError_OutOfRange);
    return nullptr;
  }

  const auto &source = sources_[source_index];
  if (!source.owner) {
    this->set_status(IndexError_InvalidArgument);
    return nullptr;
  }

  auto provider = source.owner->create_provider();
  if (!provider) {
    LOG_ERROR("Failed to create source provider, source=%zu", source_index);
    this->set_status(IndexError_Runtime);
    return nullptr;
  }

  if (provider->data_type() != source.provider_meta.data_type() ||
      provider->dimension() != source.provider_meta.dimension() ||
      provider->element_size() != source.provider_meta.element_size()) {
    LOG_ERROR("Source provider meta changed, source=%zu", source_index);
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  if (source.quantizer &&
      (provider->data_type() != source.quantizer->meta().data_type() ||
       provider->dimension() != source.quantizer->meta().dimension() ||
       provider->element_size() != source.quantizer->meta().element_size())) {
    LOG_ERROR("Source provider meta does not match quantizer, source=%zu",
              source_index);
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  if (!source.need_revert &&
      (provider->data_type() != output_meta_.data_type() ||
       provider->dimension() != output_meta_.dimension() ||
       provider->element_size() != output_meta_.element_size())) {
    LOG_ERROR(
        "Source provider meta does not match merged holder output, source=%zu",
        source_index);
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  if (validate_planned_count && provider->count() != source.provider_count) {
    LOG_ERROR(
        "Source provider count changed after filter planning, "
        "source=%zu expected=%zu actual=%zu",
        source_index, source.provider_count, provider->count());
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  return provider;
}

bool MergedProviderIndexHolder::keep(size_t source_index,
                                     size_t ordinal) const {
  if (!has_filter_) {
    return true;
  }
  const auto &bits = sources_[source_index].keep_bits;
  size_t word = ordinal / kBitsPerWord;
  return word < bits.size() &&
         ((bits[word] >> (ordinal % kBitsPerWord)) & uint64_t{1}) != 0;
}

bool MergedProviderIndexHolder::canceled() const {
  return stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed);
}

void MergedProviderIndexHolder::set_status(int status) {
  if (status == 0) {
    return;
  }
  int expected = 0;
  status_.compare_exchange_strong(expected, status, std::memory_order_relaxed);
}

}  // namespace core
}  // namespace zvec
