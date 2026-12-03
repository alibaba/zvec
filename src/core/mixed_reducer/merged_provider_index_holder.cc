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
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_error.h>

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

constexpr size_t kRankGroupSize = 256;

int DecodeRow(const MergedProviderIndexHolder::Source &source, const void *data,
              size_t row_bytes, ailego::BudgetedStringWorkspace &scratch) {
  scratch.reserve(row_bytes);
  scratch.value.clear();
  const int ret =
      source.quantizer
          ? source.quantizer->dequantize(data, source.provider_meta,
                                         &scratch.value)
          : source.reformer->revert(data, source.provider_meta, &scratch.value);
  if (ret != 0) return ret;
  return scratch.value.size() == row_bytes ? 0 : IndexError_Mismatch;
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

class MergedProviderIndexHolder::SnapshotRows {
 public:
  SnapshotRows(size_t row_bytes, size_t source_count)
      : row_bytes_(row_bytes),
        rows_per_block_(std::max<size_t>(
            1, std::min(source_count, kBlockBytes / row_bytes))) {}

  void append(const void *row) {
    const size_t bytes_per_block = rows_per_block_ * row_bytes_;
    if (blocks_.empty() || blocks_.back().size() == bytes_per_block) {
      // Growing the directory moves only block handles. Each payload is
      // allocated once and stays at the same address for the holder lifetime.
      auto &block = blocks_.emplace_back();
      if (bytes_per_block > block.max_size()) throw std::bad_alloc();
      block.reserve(bytes_per_block);
    }
    const auto *bytes = static_cast<const char *>(row);
    blocks_.back().insert(blocks_.back().end(), bytes, bytes + row_bytes_);
  }

  const void *row(size_t rank) const {
    return blocks_[rank / rows_per_block_].data() +
           (rank % rows_per_block_) * row_bytes_;
  }

  class Iterator final : public IndexHolder::Iterator {
   public:
    Iterator(const SnapshotRows &rows, size_t count)
        : rows_(rows), count_(count) {}

    const void *data() const override {
      return is_valid() ? rows_.row(rank_) : nullptr;
    }

    bool is_valid() const override {
      return rank_ < count_;
    }

    uint64_t key() const override {
      return rank_;
    }

    void next() override {
      if (is_valid()) ++rank_;
    }

   private:
    const SnapshotRows &rows_;
    const size_t count_;
    size_t rank_{0};
  };

 private:
  static constexpr size_t kBlockBytes = 64 * 1024;
  const size_t row_bytes_;
  const size_t rows_per_block_;
  ailego::BudgetedVector<ailego::BudgetedVector<char>> blocks_;
};

class MergedProviderIndexHolder::Iterator final : public IndexHolder::Iterator {
 public:
  explicit Iterator(MergedProviderIndexHolder *owner) : owner_(owner) {
    this->seek_to_kept();
  }

  const void *data() const override {
    // Consumers may read one record more than once before next(). Keep the
    // failure placeholder stable too, even though fail() invalidates us.
    if (data_prepared_) {
      return data_;
    }
    if (!this->is_valid()) {
      return nullptr;
    }
    return data_prepared_ ? data_ : prepare_data();
  }

  bool is_valid() const override {
    if (this->status() != 0 || source_index_ >= owner_->sources_.size() ||
        !source_iter_) {
      return false;
    }
    if (!source_iter_->is_valid() || this->status() != 0) return false;
    if (data_prepared_) return true;
    if (snapshot_segment_) {
      data_ = source_iter_->data();
      data_prepared_ = true;
      return true;
    }
    // The BP path can exhaust its workspace while reading or decoding a row.
    // Resolve those errors before declaring the row valid for training.
    return !owner_->prefer_ordinal_reads_ || prepare_data() != nullptr;
  }

  int status() const override {
    if (snapshot_segment_ && owner_->canceled()) {
      owner_->set_status(IndexError_Canceled);
    }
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
    reverted_.value.clear();
    this->seek_to_kept();
  }

 private:
  const void *prepare_data() const try {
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

    if (source.need_revert) {
      int ret =
          DecodeRow(source, source_data, owner_->element_size(), reverted_);
      if (ret != 0) return this->fail(ret, "Failed to revert source vector");
      source_data = reverted_.value.data();
    }
    data_ = source_data;
    data_prepared_ = true;
    return data_;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory, "Failed to allocate decoded vector");
  }

  void seek_to_kept() {
    while (owner_->status() == 0 && source_index_ < owner_->sources_.size()) {
      if (owner_->canceled()) {
        owner_->set_status(IndexError_Canceled);
        return;
      }

      const auto &source = owner_->sources_[source_index_];
      if (!source_iter_) {
        snapshot_segment_ = source.snapshot_rows != nullptr;
        if (snapshot_segment_ && output_key_ == source.output_end) {
          ++source_index_;
          continue;
        }
        source_count_ = snapshot_segment_ ? source.output_end - output_key_
                                          : source.iterated_count;
        if (snapshot_segment_) {
          source_iter_.reset(new (std::nothrow) SnapshotRows::Iterator(
              *source.snapshot_rows, source_count_));
          if (!source_iter_) {
            owner_->set_status(IndexError_NoMemory);
            return;
          }
        } else {
          source_provider_ = owner_->acquire_provider(source_index_, true);
          if (!source_provider_) return;
          source_iter_ = source_provider_->create_iterator();
        }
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
        if (source_ordinal_ >= source_count_) {
          LOG_ERROR(
              "Source provider iteration grew after filter planning, "
              "source=%zu",
              source_index_);
          owner_->set_status(IndexError_Mismatch);
          return;
        }
        if (snapshot_segment_ || owner_->keep(source_index_, source_ordinal_)) {
          return;
        }
        source_iter_->next();
        ++source_ordinal_;
      }

      if (this->status() != 0) {
        return;
      }
      if (source_ordinal_ != source_count_) {
        LOG_ERROR(
            "Source provider iteration changed after filter planning, "
            "source=%zu expected=%zu actual=%zu",
            source_index_, source_count_, source_ordinal_);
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
    if (owner_->prefer_ordinal_reads_) return nullptr;

    // Existing IndexHolder consumers expect a valid pointer after data(). Give
    // them one safe value for the current call; the shared status makes all
    // subsequent is_valid() checks false and the reducer returns the error.
    try {
      reverted_.reserve(owner_->element_size());
      reverted_.value.assign(owner_->element_size(), 0);
      data_ = reverted_.value.data();
    } catch (const std::bad_alloc &) {
      data_ = nullptr;
    }
    data_prepared_ = true;
    return data_;
  }

  MergedProviderIndexHolder *owner_{nullptr};
  size_t source_index_{0};
  size_t source_ordinal_{0};
  size_t source_count_{0};
  bool snapshot_segment_{false};
  uint64_t output_key_{0};
  IndexProvider::Pointer source_provider_{};
  IndexHolder::Iterator::Pointer source_iter_{};
  mutable ailego::BudgetedStringWorkspace reverted_;
  mutable const void *data_{nullptr};
  mutable bool data_prepared_{false};
};

size_t MergedProviderIndexHolder::Source::iterator_rank(size_t rank) const {
  if (kept_per_group.empty()) return rank;
  auto group =
      std::upper_bound(kept_per_group.begin(), kept_per_group.end(), rank);
  const size_t group_index = group - kept_per_group.begin();
  if (group_index) rank -= kept_per_group[group_index - 1];
  size_t word = group_index * (kRankGroupSize / kBitsPerWord);
  while (word < keep_bits.size()) {
    uint64_t bits = keep_bits[word];
    const size_t count = ailego_popcount32(static_cast<uint32_t>(bits)) +
                         ailego_popcount32(static_cast<uint32_t>(bits >> 32));
    if (rank < count) {
      while (rank != 0) {
        bits &= bits - 1;
        --rank;
      }
      return word * kBitsPerWord + ailego_ctz64(bits);
    }
    rank -= count;
    ++word;
  }
  return iterated_count;
}

struct MergedProviderIndexHolder::OrdinalMap {
  ailego::BudgetedVector<uint64_t> keys;
};

int MergedProviderIndexHolder::prepare_ordinal_map() {
  std::lock_guard<std::mutex> lock(ordinal_mutex_);
  if (status() != 0) return status();
  if (ordinal_map_) return 0;
  try {
    auto map = std::make_shared<OrdinalMap>();
    const int ret = build_ordinal_map(*map);
    if (ret != 0 || canceled()) {
      set_status(ret != 0 ? ret : IndexError_Canceled);
      return status();
    }
    ordinal_map_ = std::move(map);
    return 0;
  } catch (const std::bad_alloc &) {
    set_status(IndexError_NoMemory);
  } catch (const std::exception &) {
    set_status(IndexError_Runtime);
  }
  return status();
}

int MergedProviderIndexHolder::build_ordinal_map(OrdinalMap &map) {
  if (key_count_ > map.keys.max_size()) return IndexError_Overflow;
  map.keys.reserve(key_count_);
  for (size_t index = 0; index < sources_.size(); ++index) {
    const auto &source = sources_[index];
    if (source.snapshot_rows || source.consecutive_keys) continue;
    auto provider = acquire_provider(index, true);
    if (!provider) return status();
    auto iter = provider->create_iterator();
    if (!iter) return IndexError_Runtime;
    size_t ordinal = 0;
    for (; iter->is_valid(); iter->next(), ++ordinal) {
      if (iter->status() != 0) return iter->status();
      if (canceled()) return IndexError_Canceled;
      if (ordinal >= source.iterated_count) return IndexError_Mismatch;
      if (keep(index, ordinal)) {
        const uint64_t key = iter->key();
        if (iter->status() != 0) return iter->status();
        if (map.keys.size() >= key_count_) return IndexError_Mismatch;
        map.keys.push_back(key);
      }
    }
    if (iter->status() != 0) return iter->status();
    if (ordinal != source.iterated_count) return IndexError_Mismatch;
  }
  return map.keys.size() == key_count_ ? 0 : IndexError_Mismatch;
}

class MergedProviderIndexHolder::OrdinalReader final
    : public OrdinalAccessHolder::Reader {
 public:
  OrdinalReader(MergedProviderIndexHolder *owner,
                std::shared_ptr<const OrdinalMap> map)
      : owner_(owner), map_(std::move(map)) {}

  ~OrdinalReader() override {
    reset();
  }

  int read(size_t ordinal, uint64_t *key, const void **data) override try {
    if (source_index_ >= owner_->sources_.size() ||
        !owner_->sources_[source_index_].version) {
      block_ = {};
    }
    if (data) *data = nullptr;
    if (!key || !data) return IndexError_InvalidArgument;
    if (ordinal >= owner_->count()) return IndexError_OutOfRange;
    if (const int ret = select_source(ordinal); ret != 0) return fail(ret);

    const auto &source = owner_->sources_[source_index_];
    const size_t rank = ordinal - source_begin_;
    if (source.snapshot_rows) {
      *data = source.snapshot_rows->row(rank);
      *key = ordinal;
      return 0;
    }
    const uint64_t source_key =
        source.consecutive_keys ? source.first_key + source.iterator_rank(rank)
                                : map_->keys[source.key_offset + rank];
    const void *raw = nullptr;
    int ret = provider_->get_vector(source_key, block_);
    if (ret == IndexError_NotImplemented) {
      block_ = {};
      raw = provider_->get_vector(source_key);
      ret = raw ? 0 : IndexError_Runtime;
    } else if (ret == 0) {
      if (block_.type_ == IndexStorage::MemoryBlock::MBT_HEAP_SCRATCH &&
          block_.scratch_size_ < source.provider_meta.element_size())
        return fail(IndexError_Mismatch);
      raw = block_.data();
    }
    if (ret != 0) return fail(ret);
    if (!raw) return fail(IndexError_Runtime);
    if (source.need_revert) {
      ret = DecodeRow(source, raw, owner_->element_size(), scratch_);
      if (ret != 0) return fail(ret);
      raw = scratch_.value.data();
    }
    *data = raw;
    *key = ordinal;
    return 0;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory);
  }

  void reset() override {
    block_ = {};
    provider_.reset();
    scratch_ = {};
    source_index_ = std::numeric_limits<size_t>::max();
  }

 private:
  int select_source(size_t ordinal) {
    if (owner_->status() != 0) return owner_->status();
    if (owner_->canceled()) return IndexError_Canceled;
    if (source_index_ < owner_->sources_.size() && ordinal >= source_begin_ &&
        ordinal < owner_->sources_[source_index_].output_end &&
        (provider_ || owner_->sources_[source_index_].snapshot_rows))
      return 0;
    reset();
    auto &sources = owner_->sources_;
    auto it = std::upper_bound(
        sources.begin(), sources.end(), ordinal,
        [](size_t n, const Source &s) { return n < s.output_end; });
    if (it == sources.end()) return IndexError_OutOfRange;
    source_index_ = it - sources.begin();
    source_begin_ = source_index_ ? sources[source_index_ - 1].output_end : 0;
    if (it->snapshot_rows) return 0;
    auto provider = owner_->acquire_provider(source_index_, true);
    if (!provider) return owner_->status();
    provider_ = std::move(provider);
    return 0;
  }

  int fail(int status) {
    block_ = {};
    scratch_ = {};
    if (status != IndexError_NoMemory) owner_->set_status(status);
    return status;
  }

  MergedProviderIndexHolder *owner_;
  std::shared_ptr<const OrdinalMap> map_;
  IndexProvider::Pointer provider_{};
  IndexStorage::MemoryBlock block_{};
  ailego::BudgetedStringWorkspace scratch_;
  size_t source_index_{std::numeric_limits<size_t>::max()};
  size_t source_begin_{0};
};

int MergedProviderIndexHolder::create_ordinal_reader(
    OrdinalAccessHolder::Reader::Pointer *reader) try {
  if (!reader || !initialized_) {
    return IndexError_InvalidArgument;
  }
  if (status() != 0) {
    return status();
  }
  // Builders on the ordinary path retain their established conversion policy.
  for (const auto &source : sources_) {
    if (source.need_revert && !source.snapshot_rows && !prefer_ordinal_reads_) {
      return IndexError_NotImplemented;
    }
  }
  if (canceled()) {
    set_status(IndexError_Canceled);
    return status();
  }
  int ret = prepare_ordinal_map();
  if (ret != 0) {
    set_status(ret);
    return ret;
  }
  std::unique_ptr<OrdinalReader> result(new (std::nothrow)
                                            OrdinalReader(this, ordinal_map_));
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
  for (const auto &source : sources_) {
    if (!source.snapshot_rows && source.need_revert) {
      return IndexError_NotImplemented;
    }
  }
  auto owners =
      std::make_shared<ailego::BudgetedVector<std::shared_ptr<const void>>>();
  owners->reserve(sources_.size());
  for (size_t i = 0; i < sources_.size(); ++i) {
    if (canceled()) {
      set_status(IndexError_Canceled);
      return status();
    }
    if (const auto &rows = sources_[i].snapshot_rows) {
      owners->emplace_back(rows);
      continue;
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
    ailego::MemoryReservation source_memory, bool prefer_ordinal_reads)
    : output_meta_(output_meta),
      source_memory_(std::move(source_memory)),
      prefer_ordinal_reads_(prefer_ordinal_reads) {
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
    source.provider_count = provider->count();
    if (source.provider_count >
        std::numeric_limits<uint64_t>::max() - logical_id_base) {
      this->set_status(IndexError_Overflow);
      return this->status();
    }

    source.logical_id_base = logical_id_base;
    source.keep_bits.clear();
    const bool keep_filter_map = has_filter_ && !source.snapshot_required;
    if (keep_filter_map) {
      const size_t provider_count = source.provider_count;
      source.keep_bits.reserve(provider_count / kBitsPerWord +
                               (provider_count % kBitsPerWord != 0));
    }

    std::shared_ptr<SnapshotRows> snapshot;
    if (source.snapshot_required) {
      snapshot =
          std::make_shared<SnapshotRows>(element_size(), source.provider_count);
    }

    auto iter = provider->create_iterator();
    if (!iter) {
      LOG_ERROR("Failed to create source provider iterator, source=%zu",
                source_index);
      this->set_status(IndexError_Runtime);
      return this->status();
    }

    const size_t source_begin = count_;
    source.consecutive_keys = prefer_ordinal_reads_ && !snapshot;
    size_t ordinal = 0;
    bool data_validated = false;
    ailego::BudgetedStringWorkspace decoded;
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

      if (ordinal == 0) source.first_key = key;
      if (source.consecutive_keys &&
          (key < ordinal || key - ordinal != source.first_key)) {
        source.consecutive_keys = false;
      }
      bool keep_item = !has_filter_ || !filter(source.logical_id_base + key);
      if (keep_filter_map) {
        AppendBit(&source.keep_bits, ordinal, keep_item);
      }
      if (keep_item) {
        if (!data_validated || snapshot) {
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
            int ret = DecodeRow(source, source_data, element_size(), decoded);
            if (ret != 0) {
              LOG_ERROR("Failed to decode source vector, source=%zu ret=%d",
                        source_index, ret);
              this->set_status(ret);
              return this->status();
            }
            source_data = decoded.value.data();
          }
          if (snapshot) {
            snapshot->append(source_data);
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
      if (source.consecutive_keys && keep_filter_map &&
          ordinal % kRankGroupSize == kRankGroupSize - 1)
        source.kept_per_group.push_back(count_ - source_begin);
    }
    if (iter->status() != 0) {
      this->set_status(iter->status());
      return this->status();
    }
    source.iterated_count = ordinal;
    source.output_end = count_;
    source.snapshot_rows = std::move(snapshot);
    if (source.snapshot_rows) {
      iter.reset();
      provider.reset();
      source.owner.reset();
      source.reformer.reset();
      source.quantizer.reset();
    }
    const size_t retained = count_ - source_begin;
    if (!source.consecutive_keys || retained == ordinal || retained == 0) {
      decltype(source.kept_per_group)().swap(source.kept_per_group);
    } else if (keep_filter_map && ordinal % kRankGroupSize != 0) {
      source.kept_per_group.push_back(retained);
    }
    source.key_offset = key_count_;
    if (!source.snapshot_rows && !source.consecutive_keys) {
      if (retained > std::numeric_limits<size_t>::max() - key_count_) {
        set_status(IndexError_Overflow);
        return status();
      }
      key_count_ += retained;
    }
    logical_id_base += source.provider_count;
  }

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
  if (!initialized_) return nullptr;
  if (status() != 0 && !prefer_ordinal_reads_) return nullptr;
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

  auto provider =
      source.version ? source.version : source.owner->create_provider();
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
