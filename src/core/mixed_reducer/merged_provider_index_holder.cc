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
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_error.h>

namespace zvec {
namespace core {

namespace testing {
int &merged_iterator_create_skip() {
  thread_local int skip = 0;
  return skip;
}

int &merged_iterator_create_failures() {
  thread_local int remaining = 0;
  return remaining;
}

int &merged_iterator_read_skip() {
  thread_local int skip = 0;
  return skip;
}

int &merged_iterator_read_failures() {
  thread_local int remaining = 0;
  return remaining;
}
}  // namespace testing

namespace {

constexpr size_t kBitsPerWord = sizeof(uint64_t) * 8;
constexpr size_t kRankGroupSize = 256;
constexpr size_t kFilterChunkOrdinals = 16384;
constexpr size_t kWordsPerGroup = kRankGroupSize / kBitsPerWord;
constexpr size_t kSparseBlockWords = 64;  // 512 B per full sparse page.
constexpr size_t kSparseBlockNarrowMax = kSparseBlockWords * 2;  // 128 uint32_t.
constexpr size_t kSparseBlockWideMax = kSparseBlockWords;        // 64 uint64_t.

static_assert(kFilterChunkOrdinals % kRankGroupSize == 0);
static_assert(kRankGroupSize % kBitsPerWord == 0);
static_assert(std::is_nothrow_move_constructible_v<
              MergedProviderIndexHolder::Source::FilterBlock>);

size_t SparseBlockOrdinalAt(
    const MergedProviderIndexHolder::Source::FilterBlock &block, bool wide,
    size_t index) {
  if (wide) {
    return static_cast<size_t>(block.data[index]);
  }
  const uint64_t word = block.data[index / 2];
  return static_cast<size_t>((index % 2 == 0) ? (word & 0xFFFFFFFFULL)
                                              : (word >> 32));
}

void PushSparseBlockOrdinal(
    MergedProviderIndexHolder::Source::FilterBlock *block, bool wide,
    size_t ordinal) {
  if (wide) {
    block->data.push_back(static_cast<uint64_t>(ordinal));
  } else {
    const size_t idx = block->count;
    if (idx % 2 == 0) {
      block->data.push_back(static_cast<uint64_t>(ordinal));
    } else {
      block->data.back() |= static_cast<uint64_t>(ordinal) << 32;
    }
  }
  ++block->count;
}

size_t SparseBlockLowerBound(
    const MergedProviderIndexHolder::Source::FilterBlock &block, bool wide,
    size_t target) {
  size_t lo = 0;
  size_t hi = block.count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (SparseBlockOrdinalAt(block, wide, mid) < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

void AppendBit(ailego::BudgetedVector<uint64_t> *bits, size_t ordinal,
               bool value) {
  if (ordinal % kBitsPerWord == 0) {
    bits->push_back(0);
  }
  if (value) {
    bits->back() |= uint64_t{1} << (ordinal % kBitsPerWord);
  }
}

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

class MergedProviderIndexHolder::Iterator final : public IndexHolder::Iterator {
 public:
  explicit Iterator(MergedProviderIndexHolder *owner) : owner_(owner) {
    this->seek_to_kept();
  }

  const void *data() const override {
    // A valid row remains readable until next(), even if a different
    // iterator reports an error in the meantime.
    if (data_prepared_) {
      return data_;
    }
    if (!this->is_valid()) {
      return nullptr;
    }
    return prepare_data();
  }

  bool is_valid() const override {
    if (this->status() != 0 || source_index_ >= owner_->sources_.size() ||
        !source_iter_) {
      return false;
    }
    if (!source_iter_->is_valid() || this->status() != 0) return false;
    if (owner_->canceled()) {
      this->fail(IndexError_Canceled, "Read vector canceled");
      return false;
    }
    if (!owner_->source_session_active(source_index_)) {
      this->fail(IndexError_NoReady, "Source index session closed or reopened");
      return false;
    }
    return true;
  }

  int status() const override {
    if (iter_status_ != 0) {
      return iter_status_;
    }
    if (source_iter_) {
      const int err = source_iter_->status();
      if (err != 0) {
        iter_status_ = err;
        if (err != IndexError_NoMemory) owner_->set_status(err);
        return err;
      }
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
    if (!owner_->source_session_active(source_index_)) {
      return this->fail(IndexError_NoReady,
                        "Source index session closed or reopened");
    }
    int &fail_read = testing::merged_iterator_read_failures();
    if (fail_read > 0) {
      int &skip_read = testing::merged_iterator_read_skip();
      if (skip_read > 0) {
        --skip_read;
      } else {
        --fail_read;
        return this->fail(IndexError_NoMemory, "Failed to read source vector");
      }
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

  void seek_to_kept() try {
    while (this->status() == 0 && source_index_ < owner_->sources_.size()) {
      if (owner_->canceled()) {
        owner_->set_status(IndexError_Canceled);
        return;
      }

      const auto &source = owner_->sources_[source_index_];
      if (!source_iter_) {
        source_provider_ = owner_->acquire_provider(source_index_, true);
        if (!source_provider_) return;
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
  } catch (const std::bad_alloc &) {
    (void)fail(IndexError_NoMemory, "Failed to allocate source iterator");
  }

  const void *fail(int status, const char *message) const {
    LOG_ERROR("%s, source=%zu ordinal=%zu ret=%d", message, source_index_,
              source_ordinal_, status);
    iter_status_ = status;
    if (status != IndexError_NoMemory) owner_->set_status(status);
    return nullptr;
  }

  MergedProviderIndexHolder *owner_{nullptr};
  size_t source_index_{0};
  size_t source_ordinal_{0};
  uint64_t output_key_{0};
  IndexProvider::Pointer source_provider_{};
  IndexHolder::Iterator::Pointer source_iter_{};
  mutable ailego::BudgetedStringWorkspace reverted_;
  mutable const void *data_{nullptr};
  mutable bool data_prepared_{false};
  mutable int iter_status_{0};
};

struct MergedProviderIndexHolder::OrdinalMap {
  struct SourceSlice {
    bool use_keys{false};
    size_t key_offset{0};
    size_t group_offset{0};
    size_t group_count{0};
  };

  ailego::BudgetedVector<SourceSlice> sources;
  ailego::BudgetedVector<uint64_t> keys;
  ailego::BudgetedVector<size_t> kept_per_group;

  size_t iterator_rank(const Source &source, size_t source_index,
                       size_t rank) const {
    const auto &slice = sources[source_index];
    if (slice.group_count == 0) {
      if (source.filter_blocks.empty()) {
        return rank;
      }
      const auto it = std::upper_bound(
          source.filter_blocks.begin(), source.filter_blocks.end(), rank,
          [](size_t r, const Source::FilterBlock &b) {
            return r < b.cumulative_kept;
          });
      if (it == source.filter_blocks.end()) {
        return source.iterated_count;
      }
      const size_t pos =
          static_cast<size_t>(it - source.filter_blocks.begin());
      size_t local_rank =
          pos == 0 ? rank : rank - source.filter_blocks[pos - 1].cumulative_kept;
      if (!it->is_bitmap) {
        return local_rank < it->count
                   ? SparseBlockOrdinalAt(*it, source.wide_ordinals, local_rank)
                   : source.iterated_count;
      }
      const size_t chunk_begin = it->end_ordinal - kFilterChunkOrdinals;
      for (size_t word = 0; word < it->data.size(); ++word) {
        uint64_t bits = it->data[word];
        const size_t count =
            ailego_popcount32(static_cast<uint32_t>(bits)) +
            ailego_popcount32(static_cast<uint32_t>(bits >> 32));
        if (local_rank < count) {
          while (local_rank != 0) {
            bits &= bits - 1;
            --local_rank;
          }
          return chunk_begin + word * kBitsPerWord + ailego_ctz64(bits);
        }
        local_rank -= count;
      }
      return source.iterated_count;
    }
    const auto group_begin_it = kept_per_group.begin() + slice.group_offset;
    const auto group_end_it = group_begin_it + slice.group_count;
    const auto group = std::upper_bound(group_begin_it, group_end_it, rank);
    if (group == group_end_it) {
      return source.iterated_count;
    }
    const size_t group_index = static_cast<size_t>(group - group_begin_it);
    if (group_index != 0) rank -= group_begin_it[group_index - 1];
    const size_t group_begin = group_index * kRankGroupSize;
    auto it = std::upper_bound(
        source.filter_blocks.begin(), source.filter_blocks.end(), group_begin,
        [](size_t ord, const Source::FilterBlock &b) {
          return ord < b.end_ordinal;
        });
    if (it == source.filter_blocks.end()) {
      return source.iterated_count;
    }
    if (it->is_bitmap) {
      const size_t chunk_begin = it->end_ordinal - kFilterChunkOrdinals;
      if (group_begin < chunk_begin) {
        return source.iterated_count;
      }
      size_t word = (group_begin - chunk_begin) / kBitsPerWord;
      while (word < it->data.size()) {
        uint64_t bits = it->data[word];
        const size_t count =
            ailego_popcount32(static_cast<uint32_t>(bits)) +
            ailego_popcount32(static_cast<uint32_t>(bits >> 32));
        if (rank < count) {
          while (rank != 0) {
            bits &= bits - 1;
            --rank;
          }
          return chunk_begin + word * kBitsPerWord + ailego_ctz64(bits);
        }
        rank -= count;
        ++word;
      }
      return source.iterated_count;
    }
    size_t pos = SparseBlockLowerBound(*it, source.wide_ordinals, group_begin);
    while (it != source.filter_blocks.end() && !it->is_bitmap) {
      const size_t avail = pos < it->count ? static_cast<size_t>(it->count - pos)
                                           : 0;
      if (rank < avail) {
        return SparseBlockOrdinalAt(*it, source.wide_ordinals, pos + rank);
      }
      rank -= avail;
      ++it;
      pos = 0;
    }
    return source.iterated_count;
  }
};

int MergedProviderIndexHolder::prepare_ordinal_map() {
  std::lock_guard<std::mutex> lock(ordinal_mutex_);
  if (status() != 0) return status();
  if (ordinal_map_) return 0;
  try {
    auto map = std::make_shared<OrdinalMap>();
    const int ret = build_ordinal_map(*map);
    if (ret != 0 || canceled()) {
      const int error = ret != 0 ? ret : IndexError_Canceled;
      if (error != IndexError_NoMemory) set_status(error);
      return error;
    }
    ordinal_map_ = std::move(map);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    set_status(IndexError_Runtime);
  }
  return status();
}

int MergedProviderIndexHolder::build_ordinal_map(OrdinalMap &map) {
  if (sources_.size() > map.sources.max_size()) return IndexError_Overflow;
  map.sources.reserve(sources_.size());

  size_t total_keys = 0;
  size_t total_groups = 0;
  size_t source_begin = 0;
  for (size_t index = 0; index < sources_.size(); ++index) {
    const auto &source = sources_[index];
    const size_t retained = source.output_end - source_begin;
    source_begin = source.output_end;

    OrdinalMap::SourceSlice slice{};
    if (retained == 0) {
      map.sources.push_back(slice);
      continue;
    }
    if (!source.consecutive_keys) {
      if (retained > std::numeric_limits<size_t>::max() - total_keys) {
        return IndexError_Overflow;
      }
      slice.use_keys = true;
      slice.key_offset = total_keys;
      total_keys += retained;
    } else if (retained < source.iterated_count) {
      if (!source.has_bitmap_block) {
        // Paged sparse ordinal blocks already map rank -> ordinal without
        // allocating an additional key or rank table.
      } else {
        const size_t num_groups =
            source.iterated_count / kRankGroupSize +
            (source.iterated_count % kRankGroupSize != 0);
        // Pick the smaller representation now that the filtered count is known:
        // per-row keys win under high filter rates, group rank tables win under
        // low filter rates.
        const bool keys_not_larger =
            retained <= std::numeric_limits<size_t>::max() / sizeof(uint64_t) &&
            num_groups <= std::numeric_limits<size_t>::max() / sizeof(size_t) &&
            retained * sizeof(uint64_t) <= num_groups * sizeof(size_t);
        if (keys_not_larger) {
          if (retained > std::numeric_limits<size_t>::max() - total_keys) {
            return IndexError_Overflow;
          }
          slice.use_keys = true;
          slice.key_offset = total_keys;
          total_keys += retained;
        } else {
          if (num_groups > std::numeric_limits<size_t>::max() - total_groups) {
            return IndexError_Overflow;
          }
          slice.group_offset = total_groups;
          slice.group_count = num_groups;
          total_groups += num_groups;
        }
      }
    }
    map.sources.push_back(slice);
  }

  if (total_keys > map.keys.max_size() ||
      total_groups > map.kept_per_group.max_size()) {
    return IndexError_Overflow;
  }
  if (total_keys > 0) {
    bool all_key_slices_consecutive = true;
    for (size_t i = 0; i < sources_.size(); ++i) {
      if (map.sources[i].use_keys && !sources_[i].consecutive_keys) {
        all_key_slices_consecutive = false;
        break;
      }
    }
    try {
      map.keys.reserve(total_keys);
    } catch (const std::bad_alloc &) {
      if (!all_key_slices_consecutive) {
        throw;
      }
      // Consecutive-key sources can resolve ranks directly via filter_blocks
      // without the optional per-row key table.
      for (auto &slice : map.sources) {
        slice.use_keys = false;
        slice.key_offset = 0;
      }
      total_keys = 0;
    }
  }
  if (total_groups > 0) {
    try {
      map.kept_per_group.reserve(total_groups);
    } catch (const std::bad_alloc &) {
      // Consecutive-key sources can still resolve ranks directly through
      // filter_blocks without the optional group acceleration table.
      for (auto &slice : map.sources) {
        slice.group_offset = 0;
        slice.group_count = 0;
      }
      total_groups = 0;
    }
  }

  source_begin = 0;
  for (size_t index = 0; index < sources_.size(); ++index) {
    const auto &source = sources_[index];
    const size_t retained = source.output_end - source_begin;
    source_begin = source.output_end;
    const auto &slice = map.sources[index];

    if (slice.use_keys && source.consecutive_keys) {
      size_t pushed = 0;
      for (const auto &block : source.filter_blocks) {
        if (!block.is_bitmap) {
          for (size_t k = 0; k < block.count; ++k) {
            const size_t ordinal =
                SparseBlockOrdinalAt(block, source.wide_ordinals, k);
            if (ordinal >= source.iterated_count ||
                map.keys.size() >= total_keys) {
              return IndexError_Mismatch;
            }
            map.keys.push_back(source.first_key + ordinal);
            ++pushed;
          }
        } else {
          const size_t chunk_begin = block.end_ordinal - kFilterChunkOrdinals;
          for (size_t word = 0; word < block.data.size(); ++word) {
            uint64_t bits = block.data[word];
            while (bits != 0) {
              const size_t ordinal =
                  chunk_begin + word * kBitsPerWord + ailego_ctz64(bits);
              if (ordinal >= source.iterated_count ||
                  map.keys.size() >= total_keys) {
                return IndexError_Mismatch;
              }
              map.keys.push_back(source.first_key + ordinal);
              ++pushed;
              bits &= bits - 1;
            }
          }
        }
      }
      if (pushed != retained) return IndexError_Mismatch;
    } else if (slice.use_keys) {
      auto provider = acquire_provider(index, true);
      if (!provider) return status();
      auto iter = provider->create_iterator();
      if (!iter) return IndexError_Runtime;
      size_t ordinal = 0;
      size_t pushed = 0;
      for (; iter->is_valid(); iter->next(), ++ordinal) {
        if (iter->status() != 0) return iter->status();
        if (canceled()) return IndexError_Canceled;
        if (ordinal >= source.iterated_count) return IndexError_Mismatch;
        if (keep(index, ordinal)) {
          const uint64_t key = iter->key();
          if (iter->status() != 0) return iter->status();
          if (map.keys.size() >= total_keys) return IndexError_Mismatch;
          map.keys.push_back(key);
          ++pushed;
        }
      }
      if (iter->status() != 0) return iter->status();
      if (ordinal != source.iterated_count || pushed != retained) {
        return IndexError_Mismatch;
      }
    } else if (slice.group_count > 0) {
      size_t running_kept = 0;
      size_t block_pos = 0;
      size_t item_pos = 0;
      for (size_t group = 0; group < slice.group_count; ++group) {
        const size_t group_begin = group * kRankGroupSize;
        const size_t group_end = group_begin + kRankGroupSize;
        while (block_pos < source.filter_blocks.size()) {
          const auto &block = source.filter_blocks[block_pos];
          if (block.is_bitmap) {
            const size_t chunk_begin = block.end_ordinal - kFilterChunkOrdinals;
            if (chunk_begin >= group_end) {
              break;
            }
            const size_t word_begin =
                (group_begin - chunk_begin) / kBitsPerWord;
            const size_t word_end =
                std::min(word_begin + kWordsPerGroup, block.data.size());
            for (size_t word = word_begin; word < word_end; ++word) {
              const uint64_t bits = block.data[word];
              running_kept +=
                  ailego_popcount32(static_cast<uint32_t>(bits)) +
                  ailego_popcount32(static_cast<uint32_t>(bits >> 32));
            }
            if (block.end_ordinal <= group_end) {
              ++block_pos;
              item_pos = 0;
            }
            break;
          }
          while (item_pos < block.count &&
                 SparseBlockOrdinalAt(block, source.wide_ordinals, item_pos) <
                     group_end) {
            ++running_kept;
            ++item_pos;
          }
          if (item_pos >= block.count) {
            ++block_pos;
            item_pos = 0;
          } else {
            break;
          }
        }
        map.kept_per_group.push_back(running_kept);
      }
      if (running_kept != retained) return IndexError_Mismatch;
    }
  }
  return (map.keys.size() == total_keys &&
          map.kept_per_group.size() == total_groups)
             ? 0
             : IndexError_Mismatch;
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
    block_ = {};
    if (data) *data = nullptr;
    if (!key || !data) return IndexError_InvalidArgument;
    if (ordinal >= owner_->count()) return IndexError_OutOfRange;
    if (const int ret = select_source(ordinal); ret != 0) return fail(ret);
    if (!owner_->source_session_active(source_index_)) {
      reset();
      return fail(IndexError_NoReady);
    }

    const auto &source = owner_->sources_[source_index_];
    const auto &slice = map_->sources[source_index_];
    const size_t rank = ordinal - source_begin_;
    const uint64_t source_key =
        slice.use_keys ? map_->keys[slice.key_offset + rank]
                       : source.first_key +
                             map_->iterator_rank(source, source_index_, rank);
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
    *data = raw;
    *key = ordinal;
    return 0;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory);
  }

  void reset() override {
    block_ = {};
    provider_.reset();
    source_index_ = std::numeric_limits<size_t>::max();
  }

 private:
  int select_source(size_t ordinal) {
    if (owner_->status() != 0) return owner_->status();
    if (owner_->canceled()) return IndexError_Canceled;
    if (provider_ && ordinal >= source_begin_ &&
        ordinal < owner_->sources_[source_index_].output_end)
      return 0;
    reset();
    auto &sources = owner_->sources_;
    auto it = std::upper_bound(
        sources.begin(), sources.end(), ordinal,
        [](size_t n, const Source &s) { return n < s.output_end; });
    if (it == sources.end()) return IndexError_OutOfRange;
    source_index_ = it - sources.begin();
    source_begin_ = source_index_ ? sources[source_index_ - 1].output_end : 0;
    auto provider = owner_->acquire_provider(source_index_, true);
    if (!provider) return owner_->status();
    provider_ = std::move(provider);
    return 0;
  }

  int fail(int status) {
    block_ = {};
    if (status != IndexError_NoMemory) owner_->set_status(status);
    return status;
  }

  MergedProviderIndexHolder *owner_;
  std::shared_ptr<const OrdinalMap> map_;
  IndexProvider::Pointer provider_{};
  IndexStorage::MemoryBlock block_{};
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
  // Builders materialize decoded rows from the sequential iterator.
  for (const auto &source : sources_) {
    if (source.need_revert) {
      return IndexError_NotImplemented;
    }
  }
  if (canceled()) {
    set_status(IndexError_Canceled);
    return status();
  }
  int ret = prepare_ordinal_map();
  if (ret != 0) {
    if (ret != IndexError_NoMemory) set_status(ret);
    return ret;
  }
  std::shared_ptr<const OrdinalMap> map;
  {
    std::lock_guard<std::mutex> lock(ordinal_mutex_);
    map = ordinal_map_;
  }
  std::unique_ptr<OrdinalReader> result(
      new (std::nothrow) OrdinalReader(this, std::move(map)));
  if (!result) {
    return IndexError_NoMemory;
  }
  *reader = std::move(result);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  set_status(IndexError_Runtime);
  return status();
}

int MergedProviderIndexHolder::retain_stable_data(
    std::shared_ptr<const void> *lifetime) try {
  if (!lifetime || !initialized_) return IndexError_InvalidArgument;
  if (status() != 0) return status();
  for (const auto &source : sources_) {
    if (source.need_revert) {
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
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int MergedProviderIndexHolder::validate_stable_data(bool check_layout) {
  if (status() != 0) return status();
  for (size_t i = 0; i < sources_.size(); ++i) {
    const auto &source = sources_[i];
    if (!source.owner) {
      set_status(IndexError_InvalidArgument);
      return status();
    }
    if (!source_session_active(i)) {
      LOG_ERROR("Source index session is no longer active, source=%zu", i);
      set_status(IndexError_NoReady);
      return IndexError_NoReady;
    }
    if (!check_layout) continue;

    IndexProvider::Pointer provider;
    try {
      provider = source.owner->create_provider();
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    }
    if (!provider) {
      if (!source_session_active(i)) {
        LOG_ERROR("Source index session is no longer active, source=%zu", i);
        set_status(IndexError_NoReady);
        return IndexError_NoReady;
      }
      if (source.session_active) {
        // The owning Index session is still active; treat a null provider from
        // create_provider() (e.g. new (std::nothrow) OOM) as retryable instead
        // of permanently poisoning the holder status.
        return IndexError_NoMemory;
      }
      LOG_ERROR("Failed to create source provider, source=%zu", i);
      set_status(IndexError_Runtime);
      return status();
    }
    if (provider->data_type() != source.provider_meta.data_type() ||
        provider->dimension() != source.provider_meta.dimension() ||
        provider->element_size() != source.provider_meta.element_size()) {
      LOG_ERROR("Source provider meta changed, source=%zu", i);
      set_status(IndexError_Mismatch);
      return status();
    }
    if (source.quantizer &&
        (provider->data_type() != source.quantizer->meta().data_type() ||
         provider->dimension() != source.quantizer->meta().dimension() ||
         provider->element_size() != source.quantizer->meta().element_size())) {
      LOG_ERROR("Source provider meta does not match quantizer, source=%zu", i);
      set_status(IndexError_Mismatch);
      return status();
    }
    if (!source.need_revert &&
        (provider->data_type() != output_meta_.data_type() ||
         provider->dimension() != output_meta_.dimension() ||
         provider->element_size() != output_meta_.element_size())) {
      LOG_ERROR(
          "Source provider meta does not match merged holder output, "
          "source=%zu",
          i);
      set_status(IndexError_Mismatch);
      return status();
    }
    if (provider->count() != source.provider_count) {
      LOG_ERROR(
          "Source provider count changed after filter planning, "
          "source=%zu expected=%zu actual=%zu",
          i, source.provider_count, provider->count());
      set_status(IndexError_Mismatch);
      return status();
    }
  }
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
    source.filter_blocks.clear();
    source.wide_ordinals =
        source.provider_count > std::numeric_limits<uint32_t>::max();
    source.has_bitmap_block = false;
    const size_t max_sparse_per_block =
        source.wide_ordinals ? kSparseBlockWideMax : kSparseBlockNarrowMax;
    size_t source_kept = 0;
    size_t active_chunk_index = std::numeric_limits<size_t>::max();
    size_t active_chunk_kept = 0;
    size_t active_chunk_bitmap_words = 0;
    size_t active_chunk_sparse_limit = 0;
    bool active_chunk_is_bitmap = false;
    bool active_chunk_promote_blocked = false;

    auto iter = provider->create_iterator();
    if (!iter) {
      LOG_ERROR("Failed to create source provider iterator, source=%zu",
                source_index);
      this->set_status(IndexError_Runtime);
      return this->status();
    }

    source.consecutive_keys = true;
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
      if (has_filter_) {
        if (!source.wide_ordinals &&
            ordinal > std::numeric_limits<uint32_t>::max()) {
          this->set_status(IndexError_Mismatch);
          return this->status();
        }
        const size_t chunk_index = ordinal / kFilterChunkOrdinals;
        const size_t local_ordinal = ordinal % kFilterChunkOrdinals;
        if (chunk_index != active_chunk_index) {
          active_chunk_index = chunk_index;
          active_chunk_kept = 0;
          active_chunk_is_bitmap = false;
          active_chunk_promote_blocked = false;
          const size_t chunk_begin = chunk_index * kFilterChunkOrdinals;
          const size_t chunk_ordinals =
              source.provider_count > chunk_begin
                  ? std::min(kFilterChunkOrdinals,
                             source.provider_count - chunk_begin)
                  : kFilterChunkOrdinals;
          active_chunk_bitmap_words = chunk_ordinals / kBitsPerWord +
                                      (chunk_ordinals % kBitsPerWord != 0);
          // Promote a chunk once its kept rows occupy half of a chunk bitmap
          // in sparse uint32_t pages (256 rows = 1,024 B vs 2,048 B bitmap).
          active_chunk_sparse_limit =
              std::max<size_t>(16, active_chunk_bitmap_words);
        }
        if (active_chunk_is_bitmap) {
          auto &bm = source.filter_blocks.back();
          AppendBit(&bm.data, local_ordinal, keep_item);
          if (keep_item) {
            bm.cumulative_kept = source_kept + 1;
          }
        } else if (keep_item) {
          bool promoted = false;
          if (!active_chunk_promote_blocked &&
              active_chunk_kept >= active_chunk_sparse_limit) {
            const size_t chunk_begin = chunk_index * kFilterChunkOrdinals;
            size_t first_touched = source.filter_blocks.size();
            size_t split_index = 0;
            for (size_t b = source.filter_blocks.size(); b > 0; --b) {
              const auto &blk = source.filter_blocks[b - 1];
              if (blk.is_bitmap || blk.end_ordinal <= chunk_begin) {
                break;
              }
              first_touched = b - 1;
              const size_t pos = SparseBlockLowerBound(
                  blk, source.wide_ordinals, chunk_begin);
              if (pos > 0) {
                split_index = pos;
                break;
              }
            }
            const size_t keep_blocks =
                first_touched + (split_index > 0 ? 1 : 0);
            try {
              const size_t needed_words = std::max(
                  active_chunk_bitmap_words, local_ordinal / kBitsPerWord + 1);
              ailego::BudgetedVector<uint64_t> bits;
              bits.reserve(needed_words);
              bits.resize(local_ordinal / kBitsPerWord + 1, 0);
              for (size_t b = first_touched; b < source.filter_blocks.size();
                   ++b) {
                const auto &blk = source.filter_blocks[b];
                const size_t start_k = (b == first_touched) ? split_index : 0;
                for (size_t k = start_k; k < blk.count; ++k) {
                  const size_t ord =
                      SparseBlockOrdinalAt(blk, source.wide_ordinals, k);
                  const size_t loc = ord - chunk_begin;
                  bits[loc / kBitsPerWord] |=
                      uint64_t{1} << (loc % kBitsPerWord);
                }
              }
              bits[local_ordinal / kBitsPerWord] |=
                  uint64_t{1} << (local_ordinal % kBitsPerWord);
              if (keep_blocks + 1 > source.filter_blocks.capacity()) {
                source.filter_blocks.reserve(keep_blocks + 1);
              }
              // Non-throwing commit: release trailing sparse pages and replace
              // with the single aligned bitmap block for active_chunk_index.
              while (source.filter_blocks.size() > keep_blocks) {
                source.filter_blocks.pop_back();
              }
              if (split_index > 0) {
                auto &trimmed = source.filter_blocks.back();
                trimmed.count = static_cast<uint16_t>(split_index);
                trimmed.data.resize(source.wide_ordinals
                                        ? split_index
                                        : (split_index + 1) / 2);
                if (!source.wide_ordinals && (split_index % 2 == 1)) {
                  trimmed.data.back() &= 0xFFFFFFFFULL;
                }
                trimmed.end_ordinal =
                    SparseBlockOrdinalAt(trimmed, source.wide_ordinals,
                                         split_index - 1) +
                    1;
                trimmed.cumulative_kept = source_kept - active_chunk_kept;
              }
              source.filter_blocks.emplace_back();
              auto &bm = source.filter_blocks.back();
              bm.is_bitmap = true;
              bm.end_ordinal = (chunk_index + 1) * kFilterChunkOrdinals;
              bm.cumulative_kept = source_kept + 1;
              bm.data = std::move(bits);
              active_chunk_is_bitmap = true;
              source.has_bitmap_block = true;
              promoted = true;
            } catch (const std::bad_alloc &) {
              active_chunk_promote_blocked = true;
            }
          }
          if (!promoted) {
            if (source.filter_blocks.empty() ||
                source.filter_blocks.back().is_bitmap ||
                source.filter_blocks.back().count >= max_sparse_per_block) {
              source.filter_blocks.emplace_back();
              source.filter_blocks.back().is_bitmap = false;
            }
            auto &blk = source.filter_blocks.back();
            PushSparseBlockOrdinal(&blk, source.wide_ordinals, ordinal);
            blk.end_ordinal = ordinal + 1;
            blk.cumulative_kept = source_kept + 1;
            ++active_chunk_kept;
          }
        }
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
            int ret = DecodeRow(source, source_data, element_size(), decoded);
            if (ret != 0) {
              LOG_ERROR("Failed to decode source vector, source=%zu ret=%d",
                        source_index, ret);
              this->set_status(ret);
              return this->status();
            }
          }
          data_validated = true;
        }
        if (count_ == std::numeric_limits<size_t>::max()) {
          this->set_status(IndexError_Overflow);
          return this->status();
        }
        ++source_kept;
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
    source.output_end = count_;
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
  return IndexHolder::Iterator::Pointer(new (std::nothrow) Iterator(this));
} catch (const std::bad_alloc &) {
  return nullptr;
}

int MergedProviderIndexHolder::create_sequential_iterator(
    IndexHolder::Iterator::Pointer *iter) try {
  if (!iter || !initialized_) return IndexError_InvalidArgument;
  if (status() != 0) return status();
  int &fail_create = testing::merged_iterator_create_failures();
  if (fail_create > 0) {
    int &skip_create = testing::merged_iterator_create_skip();
    if (skip_create > 0) {
      --skip_create;
    } else {
      --fail_create;
      return IndexError_NoMemory;
    }
  }
  IndexHolder::Iterator::Pointer result(new (std::nothrow) Iterator(this));
  if (!result) return IndexError_NoMemory;
  if (const int err = result->status(); err != 0) return err;
  *iter = std::move(result);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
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
  if (!source_session_active(source_index)) {
    LOG_ERROR("Source index session is no longer active, source=%zu",
              source_index);
    this->set_status(IndexError_NoReady);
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
  const auto &source = sources_[source_index];
  const auto it = std::upper_bound(
      source.filter_blocks.begin(), source.filter_blocks.end(), ordinal,
      [](size_t ord, const Source::FilterBlock &b) {
        return ord < b.end_ordinal;
      });
  if (it == source.filter_blocks.end()) {
    return false;
  }
  if (!it->is_bitmap) {
    const size_t pos =
        SparseBlockLowerBound(*it, source.wide_ordinals, ordinal);
    return pos < it->count &&
           SparseBlockOrdinalAt(*it, source.wide_ordinals, pos) == ordinal;
  }
  const size_t chunk_begin = it->end_ordinal - kFilterChunkOrdinals;
  if (ordinal < chunk_begin) {
    return false;
  }
  const size_t local = ordinal - chunk_begin;
  const size_t word = local / kBitsPerWord;
  return word < it->data.size() &&
         ((it->data[word] >> (local % kBitsPerWord)) & uint64_t{1}) != 0;
}

bool MergedProviderIndexHolder::source_session_active(
    size_t source_index) const {
  const auto &session = sources_[source_index].session_active;
  return !session || session->load(std::memory_order_acquire);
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
