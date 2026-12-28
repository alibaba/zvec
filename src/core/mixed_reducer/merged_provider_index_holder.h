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
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_filter.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_reformer.h>
#include <zvec/core/framework/index_streamer.h>
#include "utility/ordinal_access_holder.h"
#include "utility/stable_vector_holder.h"

namespace zvec {
namespace turbo {
class Quantizer;
}  // namespace turbo
namespace core {

// Document filters see the row position, including NULLs. Native filters
// use the stored key of each value.
struct MergeSlot {
  enum class Input { kDocumentSlots, kNativeSlots, kNativeValues };

  uint64_t key{};
  uint64_t filter_id{};
  bool is_null{};

  template <typename Iterator>
  int read(const Iterator &iter, size_t ordinal, uint64_t base, Input input) {
    key = iter.key();
    if (const int ret = iter.status(); ret != 0) return ret;
    is_null = input != Input::kNativeValues && key == UINT64_MAX;
    const uint64_t id =
        input == Input::kDocumentSlots || is_null ? ordinal : key;
    if (id > UINT64_MAX - base) return IndexError_Overflow;
    filter_id = base + id;
    return 0;
  }
};

/*! A multi-pass holder that presents multiple source providers as one dense
 *  sequence. Ordinal readers fetch source rows on demand.
 */
class MergedProviderIndexHolder final : public IndexHolder,
                                        public OrdinalAccessHolder,
                                        public StableVectorHolder {
 public:
  typedef std::shared_ptr<MergedProviderIndexHolder> Pointer;

  struct Source {
    // Keep the streamer alive for as long as a builder may retain this holder.
    // Providers are created lazily so the holder does not retain one provider
    // (and its source-specific buffers) for every source at the same time.
    IndexStreamer::Pointer owner{};
    IndexReformer::Pointer reformer{};
    std::shared_ptr<turbo::Quantizer> quantizer{};
    // Optional open-session token from the owning Index. Becomes false when
    // the source is closed, reopened, or destroyed before deferred output ends.
    std::shared_ptr<const std::atomic<bool>> session_active{};
    IndexQueryMeta provider_meta{};

    struct FilterBlock {
      enum class Kind : uint8_t {
        kKeptSparse16 =
            0,  // packed uint16_t offsets from begin_ordinal (4/word)
        kKeptSparse32 = 1,    // packed uint32_t global ordinals (2/word)
        kKeptSparse64 = 2,    // uint64_t global ordinals (1/word)
        kAllKept = 3,         // [begin_ordinal, end_ordinal) all kept (0 B)
        kFilteredSparse = 4,  // [begin_ordinal, end_ordinal); packed uint16_t
                              // filtered offsets
        kBitmap =
            5,  // [begin_ordinal, end_ordinal); word-trimmed bitmap (1 = kept)
        kRunSparse = 6,  // [begin_ordinal, end_ordinal); packed (uint16_t
                         // start, end_inc) runs
      };

      size_t begin_ordinal{0};
      size_t end_ordinal{0};
      // Inclusive running count of kept rows across blocks [0..this].
      size_t cumulative_kept{0};
      // Payload layout depends on kind (empty for kAllKept).
      ailego::ConditionalBudgetedVector<uint64_t> data{};
      uint16_t count{0};
      Kind kind{Kind::kKeptSparse16};

      explicit FilterBlock(bool budgeted = true)
          : data(ailego::ConditionalBudgetedAllocator<uint64_t>(budgeted)) {}
      FilterBlock(const FilterBlock &) = default;
      FilterBlock &operator=(const FilterBlock &) = default;
      FilterBlock(FilterBlock &&) noexcept = default;
      FilterBlock &operator=(FilterBlock &&) noexcept = default;
    };

    // Bounded paged directory of filter blocks. Each page holds at most
    // kPageBlocks entries so directory growth never triggers a full-directory
    // reallocation spike during filter planning.
    struct FilterBlockDir {
      static constexpr size_t kPageBlocks = 8;
      using Page = ailego::ConditionalBudgetedVector<FilterBlock>;

      bool budgeted{true};
      ailego::ConditionalBudgetedVector<Page> pages{};
      size_t total_blocks{0};

      void set_budgeted(bool enabled) {
        budgeted = enabled;
        pages = ailego::ConditionalBudgetedVector<Page>(
            ailego::ConditionalBudgetedAllocator<Page>(enabled));
        total_blocks = 0;
      }
      bool empty() const {
        return total_blocks == 0;
      }
      size_t size() const {
        return total_blocks;
      }
      void clear() {
        pages.clear();
        total_blocks = 0;
      }
      FilterBlock &back() {
        return pages.back().back();
      }
      const FilterBlock &back() const {
        return pages.back().back();
      }
      static size_t NextPageCapacity(size_t current_cap) {
        return current_cap == 0 ? 1 : (std::min)(kPageBlocks, current_cap * 2);
      }
      static size_t NextPagesCapacity(size_t current_cap) {
        if (current_cap == 0) return 1;
        return current_cap <= (std::numeric_limits<size_t>::max)() / 2
                   ? current_cap * 2
                   : current_cap + 1;
      }

      FilterBlock &emplace_back() {
        if (pages.empty() || pages.back().size() >= kPageBlocks) {
          Page new_page{
              ailego::ConditionalBudgetedAllocator<FilterBlock>(budgeted)};
          // Reserve explicitly so capacity growth is identical across all C++
          // standard libraries (MSVC 1.5x vs libstdc++/libc++ 2x) and matches
          // CommitChunkFilter's peak estimator byte-for-byte.
          new_page.reserve(1);
          new_page.emplace_back(budgeted);
          if (pages.size() == pages.capacity()) {
            pages.reserve(NextPagesCapacity(pages.capacity()));
          }
          pages.emplace_back(std::move(new_page));
          ++total_blocks;
          return pages.back().back();
        }
        auto &tail = pages.back();
        if (tail.size() == tail.capacity()) {
          tail.reserve(NextPageCapacity(tail.capacity()));
        }
        auto &block = tail.emplace_back(budgeted);
        ++total_blocks;
        return block;
      }
    };

    // Filled by init() and consumed by each merged iterator.
    uint64_t logical_id_base{0};
    size_t provider_count{0};
    size_t iterated_count{0};
    // Unified paged directory of compact per-range filter blocks chosen at
    // chunk end by minimum incremental memory cost: packed 16-bit delta-offset
    // sparse pages (with 32/64-bit upgrade for ultra-sparse cross-chunk spans),
    // 0 B all-kept runs, packed 16-bit filtered-offset blocks, packed multi-run
    // blocks, and word-trimmed chunk bitmaps.
    FilterBlockDir filter_blocks{};
    // Exclusive merged end. Consecutive keys use the unfiltered rank.
    size_t output_end{0};
    size_t output_slot_base{0};
    bool has_retained_nulls{false};
    uint64_t first_key{0};
    // 128-bit digest of the planned (ordinal, key) sequence used to detect key
    // or row-order changes across ordinal-map rebuilds and sequential passes.
    uint64_t key_seq_hash_lo{0};
    uint64_t key_seq_hash_hi{0};
    // Decode with the quantizer (preferred) or the legacy reformer.
    bool need_revert{false};
    bool wide_ordinals{false};
    // True when at least one retained source key exceeds UINT32_MAX, requiring
    // 64-bit entries if this source uses a per-row key table in OrdinalMap.
    bool has_wide_keys{false};
    // True when at least one block benefits from an optional kept_per_group
    // rank table (kBitmap or multi-run kRunSparse exceeding small scan limit).
    bool needs_rank_index{false};
    bool consecutive_keys{false};
  };

  MergedProviderIndexHolder(IndexQueryMeta output_meta,
                            std::vector<Source> sources,
                            ailego::MemoryReservation source_memory = {},
                            bool prefer_ordinal_reads = false,
                            bool budget_memory = true,
                            std::optional<uint32_t> output_base = std::nullopt);

  //! Scan source keys once, cache the filter decisions and calculate count.
  int init(const IndexFilter &filter, std::atomic<bool> *stop_flag = nullptr);

  size_t count() const override;
  size_t dimension() const override;
  IndexMeta::DataType data_type() const override;
  size_t element_size() const override;
  bool multipass() const override;
  IndexHolder::Iterator::Pointer create_iterator() override;
  int create_sequential_iterator(IndexHolder::Iterator::Pointer *iter) override;
  int create_ordinal_reader(
      OrdinalAccessHolder::Reader::Pointer *reader) override;
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override;
  int validate_stable_data(bool check_layout = true) override;
  bool budget_workspace() const override {
    return budget_memory_;
  }
  bool budget_borrowed_tables() const override {
    return budget_memory_;
  }

  bool keep(size_t source_index, size_t ordinal) const;
  size_t filtered_count() const;
  int status() const;

  // The reducer clears this after synchronous train/build finishes because a
  // provider-backed IVF builder may retain the holder until a later dump call.
  void set_stop_flag(std::atomic<bool> *stop_flag);

 private:
  class Iterator;
  class OrdinalReader;
  struct OrdinalMap;

  int acquire_ordinal_map(std::shared_ptr<const OrdinalMap> *out);
  int build_ordinal_map(OrdinalMap &map, bool verify_all_sources);

  int acquire_provider(size_t source_index, bool validate_planned_count,
                       IndexProvider::Pointer *out_provider);
  int create_source_iterator(size_t source_index,
                             const IndexProvider::Pointer &provider,
                             IndexProvider::Iterator::Pointer *out_iter);
  int validate_source_keys(size_t source_index,
                           const IndexProvider::Pointer &provider);
  bool source_session_active(size_t source_index) const;
  bool canceled() const;
  void set_status(int status);

  IndexQueryMeta output_meta_{};
  ailego::MemoryReservation source_memory_;
  std::vector<Source> sources_{};
  size_t count_{0};
  size_t filtered_count_{0};
  bool has_filter_{false};
  bool initialized_{false};
  bool prefer_ordinal_reads_{false};
  bool budget_memory_{true};
  std::optional<uint32_t> output_base_;
  std::mutex ordinal_mutex_;
  // Weak reference lets concurrent live readers share one OrdinalMap while
  // releasing the key table as soon as the last reader is destroyed.
  std::weak_ptr<OrdinalMap> ordinal_map_;
  bool ordinal_map_built_{false};
  std::atomic<int> status_{0};
  std::atomic<bool> *stop_flag_{nullptr};
};

}  // namespace core
}  // namespace zvec
