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
int &merged_iterator_create_failures() {
  thread_local int remaining = 0;
  return remaining;
}
}  // namespace testing

namespace {

constexpr size_t kBitsPerWord = sizeof(uint64_t) * 8;
constexpr size_t kRankGroupSize = 256;
constexpr size_t kFilterChunkOrdinals = 16384;
constexpr size_t kFilterChunkWords = kFilterChunkOrdinals / kBitsPerWord;
constexpr size_t kSparseBlockWords = 64;  // 512 B per full sparse page.
constexpr size_t kKeptSparse16Max = kSparseBlockWords * 4;  // 256 uint16_t.
constexpr size_t kKeptSparse32Max = kSparseBlockWords * 2;  // 128 uint32_t.
constexpr size_t kKeptSparse64Max = kSparseBlockWords;      // 64 uint64_t.
constexpr size_t kSparse16UpgradeTo32Limit = 64;
constexpr size_t kSparse16UpgradeTo64Limit = 32;
constexpr size_t kSmallRunScanLimit = 16;
constexpr size_t kBudgetAllocHeaderBytes =
    sizeof(size_t) + sizeof(ailego::ProcessRssBudget::MaterializationStamp);

static_assert(kFilterChunkOrdinals % kRankGroupSize == 0);
static_assert(kFilterChunkOrdinals % kBitsPerWord == 0);
static_assert(kFilterChunkOrdinals <= std::numeric_limits<uint16_t>::max());
static_assert(kRankGroupSize % kBitsPerWord == 0);
static_assert(std::is_nothrow_move_constructible_v<
              MergedProviderIndexHolder::Source::FilterBlock>);
static_assert(std::is_nothrow_move_constructible_v<
              MergedProviderIndexHolder::Source::FilterBlockDir::Page>);

bool IsRetryableReadError(int status) {
  return status == IndexError_NoMemory || status == IndexError_Busy;
}

using FilterBlock = MergedProviderIndexHolder::Source::FilterBlock;
using FilterBlockKind = FilterBlock::Kind;
using FilterBlockDir = MergedProviderIndexHolder::Source::FilterBlockDir;

bool IsKeptSparse(FilterBlockKind kind) {
  return kind == FilterBlockKind::kKeptSparse16 ||
         kind == FilterBlockKind::kKeptSparse32 ||
         kind == FilterBlockKind::kKeptSparse64;
}

uint16_t PackedU16At(const FilterBlock &block, size_t index) {
  const uint64_t word = block.data[index / 4];
  return static_cast<uint16_t>((word >> ((index % 4) * 16)) & 0xFFFFULL);
}

void PushPackedU16(FilterBlock *block, uint16_t value) {
  const size_t idx = block->count;
  const size_t lane = idx % 4;
  if (lane == 0) {
    block->data.push_back(static_cast<uint64_t>(value));
  } else {
    block->data.back() |= static_cast<uint64_t>(value) << (lane * 16);
  }
  ++block->count;
}

size_t PackedU16LowerBound(const FilterBlock &block, uint16_t target) {
  size_t lo = 0;
  size_t hi = block.count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (PackedU16At(block, mid) < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

size_t KeptSparseOrdinalAt(const FilterBlock &block, size_t index) {
  switch (block.kind) {
    case FilterBlockKind::kKeptSparse16:
      return block.begin_ordinal + PackedU16At(block, index);
    case FilterBlockKind::kKeptSparse32: {
      const uint64_t word = block.data[index / 2];
      return static_cast<size_t>((index % 2 == 0) ? (word & 0xFFFFFFFFULL)
                                                  : (word >> 32));
    }
    case FilterBlockKind::kKeptSparse64:
      return static_cast<size_t>(block.data[index]);
    default:
      return 0;
  }
}

size_t KeptSparseMaxCount(FilterBlockKind kind) {
  switch (kind) {
    case FilterBlockKind::kKeptSparse16:
      return kKeptSparse16Max;
    case FilterBlockKind::kKeptSparse32:
      return kKeptSparse32Max;
    case FilterBlockKind::kKeptSparse64:
      return kKeptSparse64Max;
    default:
      return 0;
  }
}

size_t KeptSparseWordsForCount(FilterBlockKind kind, size_t count) {
  switch (kind) {
    case FilterBlockKind::kKeptSparse16:
      return (count + 3) / 4;
    case FilterBlockKind::kKeptSparse32:
      return (count + 1) / 2;
    case FilterBlockKind::kKeptSparse64:
      return count;
    default:
      return 0;
  }
}

void PushKeptSparseOrdinal(FilterBlock *block, size_t ordinal) {
  switch (block->kind) {
    case FilterBlockKind::kKeptSparse16:
      PushPackedU16(block,
                    static_cast<uint16_t>(ordinal - block->begin_ordinal));
      return;
    case FilterBlockKind::kKeptSparse32: {
      const size_t idx = block->count;
      if (idx % 2 == 0) {
        block->data.push_back(static_cast<uint64_t>(ordinal));
      } else {
        block->data.back() |= static_cast<uint64_t>(ordinal) << 32;
      }
      ++block->count;
      return;
    }
    case FilterBlockKind::kKeptSparse64:
      block->data.push_back(static_cast<uint64_t>(ordinal));
      ++block->count;
      return;
    default:
      return;
  }
}

void UpgradeSparse16(FilterBlock *block, bool wide, size_t target_count) {
  const size_t saved_count = block->count;
  uint16_t offsets[kSparse16UpgradeTo32Limit];
  for (size_t i = 0; i < saved_count; ++i) {
    offsets[i] = PackedU16At(*block, i);
  }
  const size_t base = block->begin_ordinal;
  // Free the 16-bit buffer before allocating the widened buffer to eliminate
  // dual-buffer overlap.
  ailego::ConditionalBudgetedVector<uint64_t>(block->data.get_allocator())
      .swap(block->data);
  block->kind =
      wide ? FilterBlockKind::kKeptSparse64 : FilterBlockKind::kKeptSparse32;
  block->count = 0;
  block->data.reserve(KeptSparseWordsForCount(block->kind, target_count));
  for (size_t i = 0; i < saved_count; ++i) {
    PushKeptSparseOrdinal(block, base + offsets[i]);
  }
}

size_t KeptSparseLowerBound(const FilterBlock &block, size_t target) {
  size_t lo = 0;
  size_t hi = block.count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (KeptSparseOrdinalAt(block, mid) < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Returns the local offset (relative to block.begin_ordinal) of the rank-th
// kept ordinal at or after local_start in a kFilteredSparse block.
size_t FilteredSparseLocalOrdinalAt(const FilterBlock &block,
                                    size_t local_start, size_t rank) {
  const size_t flt_start =
      local_start == 0
          ? 0
          : PackedU16LowerBound(block, static_cast<uint16_t>(local_start));
  size_t lo = flt_start;
  size_t hi = block.count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (PackedU16At(block, mid) <= local_start + rank + (mid - flt_start)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return local_start + rank + (lo - flt_start);
}

bool LocateBlockByOrdinal(const FilterBlockDir &dir, size_t ordinal,
                          size_t *out_page, size_t *out_block) {
  const auto pit =
      std::upper_bound(dir.pages.begin(), dir.pages.end(), ordinal,
                       [](size_t ord, const FilterBlockDir::Page &pg) {
                         return ord < pg.back().end_ordinal;
                       });
  if (pit == dir.pages.end()) {
    return false;
  }
  const auto bit = std::upper_bound(
      pit->begin(), pit->end(), ordinal,
      [](size_t ord, const FilterBlock &blk) { return ord < blk.end_ordinal; });
  if (bit == pit->end()) {
    return false;
  }
  *out_page = static_cast<size_t>(pit - dir.pages.begin());
  *out_block = static_cast<size_t>(bit - pit->begin());
  return true;
}

const FilterBlock *FindBlockByRank(const FilterBlockDir &dir, size_t rank,
                                   size_t *prev_kept) {
  const auto pit =
      std::upper_bound(dir.pages.begin(), dir.pages.end(), rank,
                       [](size_t r, const FilterBlockDir::Page &pg) {
                         return r < pg.back().cumulative_kept;
                       });
  if (pit == dir.pages.end()) {
    return nullptr;
  }
  const auto bit = std::upper_bound(
      pit->begin(), pit->end(), rank,
      [](size_t r, const FilterBlock &blk) { return r < blk.cumulative_kept; });
  if (bit == pit->end()) {
    return nullptr;
  }
  if (bit != pit->begin()) {
    *prev_kept = (bit - 1)->cumulative_kept;
  } else if (pit != dir.pages.begin()) {
    *prev_kept = (pit - 1)->back().cumulative_kept;
  } else {
    *prev_kept = 0;
  }
  return &(*bit);
}

struct LocalRun {
  uint16_t start;
  uint16_t end_inc;
  size_t len() const {
    return static_cast<size_t>(end_inc - start) + 1;
  }
};

LocalRun RunAt(const FilterBlock &block, size_t index) {
  const uint64_t word = block.data[index / 2];
  const uint32_t pair = static_cast<uint32_t>(
      (index % 2 == 0) ? (word & 0xFFFFFFFFULL) : (word >> 32));
  return LocalRun{static_cast<uint16_t>(pair & 0xFFFFU),
                  static_cast<uint16_t>(pair >> 16)};
}

void PushRun(FilterBlock *block, uint16_t start, uint16_t end_inc) {
  const uint64_t packed =
      static_cast<uint64_t>(start) | (static_cast<uint64_t>(end_inc) << 16);
  const size_t idx = block->count;
  if (idx % 2 == 0) {
    block->data.push_back(packed);
  } else {
    block->data.back() |= packed << 32;
  }
  ++block->count;
}

size_t RunLowerBound(const FilterBlock &block, uint16_t local_target) {
  size_t lo = 0;
  size_t hi = block.count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (RunAt(block, mid).end_inc < local_target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

void GrowSparseBuffer(ailego::ConditionalBudgetedVector<uint64_t> *vec,
                      size_t target_words) {
  if (target_words <= vec->capacity()) {
    return;
  }
  uint64_t saved[kSparseBlockWords];
  const size_t n = vec->size();
  for (size_t i = 0; i < n; ++i) {
    saved[i] = (*vec)[i];
  }
  // Free the existing sparse buffer before allocating the grown buffer so
  // tail-page growth has zero dual-buffer overlap.
  ailego::ConditionalBudgetedVector<uint64_t>(vec->get_allocator()).swap(*vec);
  vec->reserve(target_words);
  for (size_t i = 0; i < n; ++i) {
    vec->push_back(saved[i]);
  }
}

// Stateful step-by-step simulator mirroring FilterBlockDir::emplace_back().
// Tracks exact live pool bytes, net steady directory growth, and transient peak
// across interleaved directory appends and per-block payload allocations.
struct DirGrowthSim {
  size_t pages_count{0};
  size_t pages_cap{0};
  size_t tail_size{0};
  size_t tail_cap{0};

  explicit DirGrowthSim(const FilterBlockDir &dir)
      : pages_count(dir.pages.size()),
        pages_cap(dir.pages.capacity()),
        tail_size(dir.pages.empty() ? 0 : dir.pages.back().size()),
        tail_cap(dir.pages.empty() ? 0 : dir.pages.back().capacity()) {}

  static size_t BlockAllocBytes(size_t slots) {
    return slots == 0 ? 0
                      : kBudgetAllocHeaderBytes + slots * sizeof(FilterBlock);
  }

  static size_t PageAllocBytes(size_t pages) {
    return pages == 0
               ? 0
               : kBudgetAllocHeaderBytes + pages * sizeof(FilterBlockDir::Page);
  }

  void step_block(size_t *live, size_t *dir_steady, size_t *peak) {
    if (pages_count == 0 || tail_size >= FilterBlockDir::kPageBlocks) {
      // FilterBlockDir::emplace_back() allocates a 1-slot Page first, then
      // moves it into pages (potentially doubling pages).
      const size_t one_slot_bytes = BlockAllocBytes(1);
      *live += one_slot_bytes;
      *dir_steady += one_slot_bytes;
      *peak = std::max(*peak, *live);
      ++pages_count;
      if (pages_count > pages_cap) {
        const size_t next_p_cap = FilterBlockDir::NextPagesCapacity(pages_cap);
        const size_t next_p_bytes = PageAllocBytes(next_p_cap);
        const size_t old_p_bytes = PageAllocBytes(pages_cap);
        *peak = std::max(*peak, *live + next_p_bytes);
        const size_t delta = next_p_bytes - old_p_bytes;
        *live += delta;
        *dir_steady += delta;
        pages_cap = next_p_cap;
      }
      tail_size = 1;
      tail_cap = 1;
    } else {
      if (tail_size == tail_cap) {
        const size_t next_cap = FilterBlockDir::NextPageCapacity(tail_cap);
        const size_t next_bytes = BlockAllocBytes(next_cap);
        const size_t old_bytes = BlockAllocBytes(tail_cap);
        *peak = std::max(*peak, *live + next_bytes);
        const size_t delta = next_bytes - old_bytes;
        *live += delta;
        *dir_steady += delta;
        tail_cap = next_cap;
      }
      ++tail_size;
    }
  }
};

// Commits one completed chunk buffered in chunk_bits[0..chunk_words-1] into
// source->filter_blocks using the candidate representation with minimum
// incremental budgeted memory cost (subject to transient peak admission).
void CommitChunkFilter(MergedProviderIndexHolder::Source *source,
                       size_t chunk_begin, size_t chunk_len,
                       const uint64_t *chunk_bits, size_t kept_count,
                       size_t run_count, size_t first_kept, size_t last_kept,
                       size_t source_kept_after) {
  if (kept_count == 0) {
    return;
  }
  auto &dir = source->filter_blocks;
  const size_t chunk_end = chunk_begin + chunk_len;
  const size_t filtered_count = chunk_len - kept_count;
  const size_t first_word = first_kept / kBitsPerWord;
  const size_t last_word = last_kept / kBitsPerWord;
  const size_t span_words = last_word - first_word + 1;
  const size_t chunk_words =
      chunk_len / kBitsPerWord + (chunk_len % kBitsPerWord != 0);

  size_t dir1_live = 0;
  size_t dir1_steady = 0;
  size_t dir1_peak = 0;
  {
    DirGrowthSim sim(dir);
    sim.step_block(&dir1_live, &dir1_steady, &dir1_peak);
  }
  auto dir_steady_cost = [&](size_t actual_dir_steady,
                             size_t add_blocks) -> size_t {
    if (add_blocks == 0) return 0;
    return std::max(actual_dir_steady, add_blocks * sizeof(FilterBlock));
  };

  constexpr size_t kNoCandidate = std::numeric_limits<size_t>::max();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t pool_cap = pool.capacity();
  const size_t pool_used = pool.used();
  const size_t available =
      (!dir.budgeted || pool_cap == 0)
          ? kNoCandidate
          : (pool_cap > pool_used ? pool_cap - pool_used : 0);

  // 1. kAllKept candidate (single contiguous kept run [run_begin, run_end)).
  const bool is_single_run = run_count == 1;
  const size_t run_begin = chunk_begin + first_kept;
  const size_t run_end = chunk_begin + last_kept + 1;
  const bool can_merge_all_kept =
      is_single_run && !dir.empty() &&
      dir.back().kind == FilterBlockKind::kAllKept &&
      dir.back().end_ordinal == run_begin;
  size_t all_kept_cost = kNoCandidate;
  size_t all_kept_peak = kNoCandidate;
  if (is_single_run) {
    if (can_merge_all_kept) {
      all_kept_cost = 0;
      all_kept_peak = 0;
    } else {
      // A run ending before chunk_end closes the tail and cannot coalesce with
      // subsequent sparse chunks, so account for one extra directory slot when
      // comparing against an open sparse tail page.
      all_kept_cost = dir_steady_cost(dir1_steady, 1) +
                      (run_end < chunk_end ? sizeof(FilterBlock) : 0);
      all_kept_peak = dir1_peak;
    }
  }

  // 2. kRunSparse candidate (multi-run packed uint16_t [start, end_inc] pairs).
  // Only consider when at least one run has length >= 2 (otherwise every point
  // is isolated and 2 B/item kKeptSparse16 is strictly tighter and stays open
  // for cross-chunk coalescing).
  const size_t run_words = (run_count + 1) / 2;
  const size_t run_payload_bytes =
      kBudgetAllocHeaderBytes + run_words * sizeof(uint64_t);
  size_t run_sparse_cost = kNoCandidate;
  size_t run_sparse_peak = kNoCandidate;
  size_t run_sparse_steady = 0;
  if (run_count >= 2 && kept_count > run_count) {
    run_sparse_cost = run_payload_bytes + dir_steady_cost(dir1_steady, 1) +
                      (run_end < chunk_end ? sizeof(FilterBlock) : 0);
    run_sparse_steady = dir1_steady + run_payload_bytes;
    run_sparse_peak = std::max(dir1_peak, run_sparse_steady);
  }

  // 3. kKeptSparse candidate (reusing an open sparse tail page when eligible).
  size_t tail_absorb = 0;
  bool tail_upgrade = false;
  size_t tail_target_words = 0;
  size_t tail_delta = 0;
  if (!dir.empty() && IsKeptSparse(dir.back().kind)) {
    const auto &back = dir.back();
    const size_t old_cap_words = back.data.capacity();
    const size_t old_cap_bytes =
        old_cap_words == 0
            ? 0
            : kBudgetAllocHeaderBytes + old_cap_words * sizeof(uint64_t);
    FilterBlockKind target_kind = back.kind;
    bool can_use_tail = true;
    if (back.kind == FilterBlockKind::kKeptSparse16 &&
        (chunk_begin + last_kept) - back.begin_ordinal >
            std::numeric_limits<uint16_t>::max()) {
      const size_t upgrade_limit = source->wide_ordinals
                                       ? kSparse16UpgradeTo64Limit
                                       : kSparse16UpgradeTo32Limit;
      if (back.count < upgrade_limit) {
        tail_upgrade = true;
        target_kind = source->wide_ordinals ? FilterBlockKind::kKeptSparse64
                                            : FilterBlockKind::kKeptSparse32;
      } else {
        can_use_tail = false;
      }
    }
    if (can_use_tail) {
      const size_t cap_items = KeptSparseMaxCount(target_kind);
      if (back.count < cap_items) {
        tail_absorb = std::min(kept_count, cap_items - back.count);
        const size_t needed_words =
            KeptSparseWordsForCount(target_kind, back.count + tail_absorb);
        if (tail_upgrade) {
          tail_target_words = needed_words;
          const size_t new_bytes =
              kBudgetAllocHeaderBytes + needed_words * sizeof(uint64_t);
          tail_delta =
              new_bytes > old_cap_bytes ? new_bytes - old_cap_bytes : 0;
        } else if (needed_words > old_cap_words) {
          tail_target_words = std::min(
              kSparseBlockWords, std::max(needed_words, old_cap_words * 2));
          const size_t new_bytes =
              kBudgetAllocHeaderBytes + tail_target_words * sizeof(uint64_t);
          tail_delta = new_bytes - old_cap_bytes;
        } else {
          tail_target_words = old_cap_words;
        }
      }
    }
  }
  const size_t rem_kept = kept_count - tail_absorb;
  // Simulate the exact interleaved commit order: first upgrade/grow the tail
  // buffer (freeing old before allocating new), then for each new sparse page
  // append one directory slot while earlier page payloads remain live, then
  // reserve that page's payload buffer.
  size_t sparse_live = tail_delta;
  size_t sparse_dir_steady = 0;
  size_t kept_sparse_peak = tail_delta;
  size_t new_sparse_bytes = 0;
  size_t new_sparse_pages = 0;
  if (rem_kept > 0) {
    DirGrowthSim sim(dir);
    size_t rem_sim = rem_kept;
    while (rem_sim > 0) {
      const size_t batch = std::min(kKeptSparse16Max, rem_sim);
      sim.step_block(&sparse_live, &sparse_dir_steady, &kept_sparse_peak);
      const size_t page_bytes =
          kBudgetAllocHeaderBytes +
          KeptSparseWordsForCount(FilterBlockKind::kKeptSparse16, batch) *
              sizeof(uint64_t);
      sparse_live += page_bytes;
      new_sparse_bytes += page_bytes;
      kept_sparse_peak = std::max(kept_sparse_peak, sparse_live);
      ++new_sparse_pages;
      rem_sim -= batch;
    }
  }
  const size_t kept_sparse_cost =
      tail_delta + new_sparse_bytes +
      dir_steady_cost(sparse_dir_steady, new_sparse_pages);

  // 4. kFilteredSparse candidate (packed uint16_t filtered offsets).
  const size_t flt_words =
      KeptSparseWordsForCount(FilterBlockKind::kKeptSparse16, filtered_count);
  const size_t flt_payload_bytes =
      kBudgetAllocHeaderBytes + flt_words * sizeof(uint64_t);
  const size_t filtered_sparse_steady =
      filtered_count > 0 ? dir1_steady + flt_payload_bytes : 0;
  const size_t filtered_sparse_cost =
      filtered_count > 0 ? flt_payload_bytes + dir_steady_cost(dir1_steady, 1)
                         : kNoCandidate;
  const size_t filtered_sparse_peak =
      filtered_count > 0 ? std::max(dir1_peak, filtered_sparse_steady)
                         : kNoCandidate;

  // 5. kBitmap candidate (trimmed to [first_word .. last_word]).
  const size_t bitmap_payload_bytes =
      kBudgetAllocHeaderBytes + span_words * sizeof(uint64_t);
  const size_t bitmap_steady = dir1_steady + bitmap_payload_bytes;
  const size_t bitmap_cost =
      bitmap_payload_bytes + dir_steady_cost(dir1_steady, 1);
  const size_t bitmap_peak = std::max(dir1_peak, bitmap_steady);

  enum class Choice : uint8_t {
    kAllKept,
    kRunSparse,
    kKeptSparse,
    kFilteredSparse,
    kBitmap,
  };
  struct Candidate {
    Choice choice;
    size_t cost;
    size_t peak;
  };
  const Candidate candidates[] = {
      {Choice::kAllKept, all_kept_cost, all_kept_peak},
      {Choice::kKeptSparse, kept_sparse_cost, kept_sparse_peak},
      {Choice::kFilteredSparse, filtered_sparse_cost, filtered_sparse_peak},
      {Choice::kRunSparse, run_sparse_cost, run_sparse_peak},
      {Choice::kBitmap, bitmap_cost, bitmap_peak},
  };
  const Candidate *chosen = &candidates[4];
  size_t best_cost = kNoCandidate;
  bool found_admissible = false;
  for (const auto &c : candidates) {
    if (c.cost == kNoCandidate) continue;
    if (c.peak <= available) {
      if (!found_admissible || c.cost < best_cost) {
        chosen = &c;
        best_cost = c.cost;
        found_admissible = true;
      }
    }
  }
  if (!found_admissible) {
    size_t best_peak = kNoCandidate;
    for (const auto &c : candidates) {
      if (c.cost == kNoCandidate) continue;
      if (c.peak < best_peak) {
        chosen = &c;
        best_peak = c.peak;
      }
    }
  }
  const Choice best = chosen->choice;

  switch (best) {
    case Choice::kAllKept: {
      if (can_merge_all_kept) {
        dir.back().end_ordinal = run_end;
        dir.back().cumulative_kept = source_kept_after;
      } else {
        auto &ak = dir.emplace_back();
        ak.kind = FilterBlockKind::kAllKept;
        ak.begin_ordinal = run_begin;
        ak.end_ordinal = run_end;
        ak.cumulative_kept = source_kept_after;
      }
      break;
    }
    case Choice::kRunSparse: {
      auto &runs = dir.emplace_back();
      runs.kind = FilterBlockKind::kRunSparse;
      runs.begin_ordinal = run_begin;
      runs.end_ordinal = run_end;
      runs.cumulative_kept = source_kept_after;
      runs.data.reserve(run_words);
      bool in_run = false;
      uint16_t cur_start = 0;
      uint16_t cur_end = 0;
      for (size_t w = first_word; w <= last_word; ++w) {
        uint64_t bits = chunk_bits[w];
        if (bits == 0) {
          if (in_run) {
            PushRun(&runs, cur_start, cur_end);
            in_run = false;
          }
          continue;
        }
        if (bits == ~uint64_t{0}) {
          const uint16_t w_start =
              static_cast<uint16_t>(w * kBitsPerWord - first_kept);
          const uint16_t w_end =
              static_cast<uint16_t>((w + 1) * kBitsPerWord - 1 - first_kept);
          if (in_run && w_start == cur_end + 1) {
            cur_end = w_end;
          } else {
            if (in_run) {
              PushRun(&runs, cur_start, cur_end);
            }
            cur_start = w_start;
            cur_end = w_end;
            in_run = true;
          }
          continue;
        }
        while (bits != 0) {
          const size_t tz = ailego_ctz64(bits);
          const uint64_t shifted = bits >> tz;
          const uint64_t inv = ~shifted;
          const size_t ones = (inv == 0)
                                  ? (kBitsPerWord - tz)
                                  : static_cast<size_t>(ailego_ctz64(inv));
          const uint16_t seg_start =
              static_cast<uint16_t>(w * kBitsPerWord + tz - first_kept);
          const uint16_t seg_end = static_cast<uint16_t>(seg_start + ones - 1);
          if (in_run && seg_start == cur_end + 1) {
            cur_end = seg_end;
          } else {
            if (in_run) {
              PushRun(&runs, cur_start, cur_end);
            }
            cur_start = seg_start;
            cur_end = seg_end;
            in_run = true;
          }
          if (tz + ones >= kBitsPerWord) {
            bits = 0;
          } else {
            bits &= ~(((uint64_t{1} << ones) - 1) << tz);
          }
        }
      }
      if (in_run) {
        PushRun(&runs, cur_start, cur_end);
      }
      if (run_count > kSmallRunScanLimit) {
        source->needs_rank_index = true;
      }
      break;
    }
    case Choice::kKeptSparse: {
      size_t running_kept = source_kept_after - kept_count;
      size_t tail_left = tail_absorb;
      if (tail_absorb > 0) {
        auto &back = dir.back();
        if (tail_upgrade) {
          UpgradeSparse16(&back, source->wide_ordinals,
                          back.count + tail_absorb);
        } else if (tail_target_words > back.data.capacity()) {
          GrowSparseBuffer(&back.data, tail_target_words);
        }
      }
      size_t page_rem = 0;
      size_t rem_after_tail = rem_kept;
      for (size_t w = first_word; w <= last_word; ++w) {
        uint64_t bits = chunk_bits[w];
        while (bits != 0) {
          const size_t ord =
              chunk_begin + w * kBitsPerWord + ailego_ctz64(bits);
          bits &= bits - 1;
          ++running_kept;
          if (tail_left > 0) {
            auto &back = dir.back();
            PushKeptSparseOrdinal(&back, ord);
            back.end_ordinal = ord + 1;
            back.cumulative_kept = running_kept;
            --tail_left;
            continue;
          }
          if (page_rem == 0) {
            const size_t batch = std::min(kKeptSparse16Max, rem_after_tail);
            auto &sp = dir.emplace_back();
            sp.kind = FilterBlockKind::kKeptSparse16;
            sp.begin_ordinal = ord;
            sp.data.reserve(
                KeptSparseWordsForCount(FilterBlockKind::kKeptSparse16, batch));
            page_rem = batch;
            rem_after_tail -= batch;
          }
          auto &sp = dir.back();
          PushKeptSparseOrdinal(&sp, ord);
          sp.end_ordinal = ord + 1;
          sp.cumulative_kept = running_kept;
          --page_rem;
        }
      }
      break;
    }
    case Choice::kFilteredSparse: {
      auto &flt = dir.emplace_back();
      flt.kind = FilterBlockKind::kFilteredSparse;
      flt.begin_ordinal = chunk_begin;
      flt.end_ordinal = chunk_end;
      flt.cumulative_kept = source_kept_after;
      flt.data.reserve(flt_words);
      for (size_t w = 0; w < chunk_words; ++w) {
        uint64_t inv = ~chunk_bits[w];
        if (w + 1 == chunk_words && (chunk_len % kBitsPerWord) != 0) {
          inv &= (uint64_t{1} << (chunk_len % kBitsPerWord)) - 1;
        }
        while (inv != 0) {
          const uint16_t loc =
              static_cast<uint16_t>(w * kBitsPerWord + ailego_ctz64(inv));
          PushPackedU16(&flt, loc);
          inv &= inv - 1;
        }
      }
      break;
    }
    case Choice::kBitmap: {
      auto &bm = dir.emplace_back();
      bm.kind = FilterBlockKind::kBitmap;
      bm.begin_ordinal = chunk_begin + first_word * kBitsPerWord;
      bm.end_ordinal =
          std::min(chunk_end, chunk_begin + (last_word + 1) * kBitsPerWord);
      bm.cumulative_kept = source_kept_after;
      bm.data.reserve(span_words);
      for (size_t w = first_word; w <= last_word; ++w) {
        bm.data.push_back(chunk_bits[w]);
      }
      source->needs_rank_index = true;
      break;
    }
  }
}

int DecodeRow(const MergedProviderIndexHolder::Source &source, const void *data,
              size_t row_bytes, bool budgeted,
              ailego::BudgetedStringWorkspace &scratch) {
  if (budgeted) {
    scratch.reserve(row_bytes);
  } else {
    scratch.value.reserve(row_bytes);
  }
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

struct KeySeqHash {
  uint64_t lo{0xcbf29ce484222325ULL};
  uint64_t hi{0x84222325cbf29ce4ULL};

  void update(size_t ordinal, uint64_t key) noexcept {
    uint64_t x = static_cast<uint64_t>(ordinal) ^ (key + 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    lo = (lo ^ x) * 0x100000001b3ULL;

    uint64_t y = key ^ (static_cast<uint64_t>(ordinal) * 0x94d049bb133111ebULL);
    y ^= y >> 31;
    y *= 0x94d049bb133111ebULL;
    y ^= y >> 29;
    hi = (hi ^ y) * 0x100000001b3ULL + 0x9e3779b97f4a7c15ULL;
  }

  bool matches(const MergedProviderIndexHolder::Source &source) const noexcept {
    return lo == source.key_seq_hash_lo && hi == source.key_seq_hash_hi;
  }
};

}  // namespace

class MergedProviderIndexHolder::Iterator final : public IndexHolder::Iterator {
 public:
  explicit Iterator(MergedProviderIndexHolder *owner)
      : owner_(owner), output_key_(owner->output_base_.value_or(0)) {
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
        if (!IsRetryableReadError(err)) owner_->set_status(err);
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
      int ret = DecodeRow(source, source_data, owner_->element_size(),
                          owner_->budget_memory_, reverted_);
      if (ret != 0) return this->fail(ret, "Failed to revert source vector");
      source_data = reverted_.value.data();
    }
    data_ = source_data;
    data_prepared_ = true;
    return data_;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory, "Failed to allocate decoded vector");
  }

  void reset_filter_cursor() {
    cursor_page_ = 0;
    cursor_block_ = 0;
    cursor_item_ = 0;
  }

  bool keep_current_ordinal(const Source &source, size_t ordinal) {
    if (!owner_->has_filter_) {
      return true;
    }
    const auto &pages = source.filter_blocks.pages;
    while (cursor_page_ < pages.size()) {
      const auto &page = pages[cursor_page_];
      const auto &blk = page[cursor_block_];
      if (ordinal < blk.end_ordinal) {
        if (ordinal < blk.begin_ordinal) {
          return false;
        }
        switch (blk.kind) {
          case FilterBlockKind::kKeptSparse16:
          case FilterBlockKind::kKeptSparse32:
          case FilterBlockKind::kKeptSparse64:
            while (cursor_item_ < blk.count &&
                   KeptSparseOrdinalAt(blk, cursor_item_) < ordinal) {
              ++cursor_item_;
            }
            return cursor_item_ < blk.count &&
                   KeptSparseOrdinalAt(blk, cursor_item_) == ordinal;
          case FilterBlockKind::kAllKept:
            return true;
          case FilterBlockKind::kFilteredSparse: {
            const uint16_t local =
                static_cast<uint16_t>(ordinal - blk.begin_ordinal);
            while (cursor_item_ < blk.count &&
                   PackedU16At(blk, cursor_item_) < local) {
              ++cursor_item_;
            }
            return !(cursor_item_ < blk.count &&
                     PackedU16At(blk, cursor_item_) == local);
          }
          case FilterBlockKind::kRunSparse: {
            const uint16_t local =
                static_cast<uint16_t>(ordinal - blk.begin_ordinal);
            while (cursor_item_ < blk.count &&
                   RunAt(blk, cursor_item_).end_inc < local) {
              ++cursor_item_;
            }
            return cursor_item_ < blk.count &&
                   RunAt(blk, cursor_item_).start <= local;
          }
          case FilterBlockKind::kBitmap: {
            const size_t local = ordinal - blk.begin_ordinal;
            const size_t word = local / kBitsPerWord;
            return word < blk.data.size() &&
                   ((blk.data[word] >> (local % kBitsPerWord)) & uint64_t{1}) !=
                       0;
          }
        }
        return false;
      }
      cursor_item_ = 0;
      if (++cursor_block_ >= page.size()) {
        ++cursor_page_;
        cursor_block_ = 0;
      }
    }
    return false;
  }

  void seek_to_kept() try {
    while (this->status() == 0 && source_index_ < owner_->sources_.size()) {
      if (owner_->canceled()) {
        owner_->set_status(IndexError_Canceled);
        return;
      }

      const auto &source = owner_->sources_[source_index_];
      if (!source_iter_) {
        const int provider_ret =
            owner_->acquire_provider(source_index_, true, &source_provider_);
        if (provider_ret != 0) {
          (void)fail(provider_ret, "Failed to acquire source provider");
          return;
        }
        const int iter_ret = owner_->create_source_iterator(
            source_index_, source_provider_, &source_iter_);
        source_ordinal_ = 0;
        source_key_hash_ = KeySeqHash{};
        reset_filter_cursor();
        if (iter_ret != 0) {
          source_provider_.reset();
          (void)fail(iter_ret, "Failed to create source provider iterator");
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
        const uint64_t source_key = source_iter_->key();
        if (this->status() != 0) {
          return;
        }
        source_key_hash_.update(source_ordinal_, source_key);
        if (keep_current_ordinal(source, source_ordinal_)) {
          if (!owner_->output_base_ || source_key != UINT64_MAX) return;
          ++output_key_;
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
      if (!source_key_hash_.matches(source)) {
        LOG_ERROR(
            "Source provider keys or row order changed after filter planning, "
            "source=%zu",
            source_index_);
        owner_->set_status(IndexError_Mismatch);
        return;
      }
      source_iter_.reset();
      source_provider_.reset();
      ++source_index_;
      reset_filter_cursor();
    }
  } catch (const std::bad_alloc &) {
    (void)fail(IndexError_NoMemory, "Failed to allocate source iterator");
  }

  const void *fail(int status, const char *message) const noexcept {
    iter_status_ = status;
    if (!IsRetryableReadError(status)) {
      owner_->set_status(status);
    }
    try {
      LOG_ERROR("%s, source=%zu ordinal=%zu ret=%d", message, source_index_,
                source_ordinal_, status);
    } catch (...) {
    }
    return nullptr;
  }

  MergedProviderIndexHolder *owner_{nullptr};
  size_t source_index_{0};
  size_t source_ordinal_{0};
  size_t cursor_page_{0};
  size_t cursor_block_{0};
  size_t cursor_item_{0};
  uint64_t output_key_{0};
  KeySeqHash source_key_hash_{};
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
    bool wide_keys{false};
    size_t key_offset{0};
    size_t output_key_offset{0};
    size_t group_offset{0};
    size_t group_count{0};
  };

  struct GroupCache {
    size_t source_index{std::numeric_limits<size_t>::max()};
    size_t group_index{0};
    size_t group_prev_kept{0};
    size_t group_end_kept{0};
    size_t page_idx{0};
    size_t block_idx{0};
    size_t first_run_idx{0};
    bool has_first_run{false};

    void reset() {
      source_index = std::numeric_limits<size_t>::max();
      has_first_run = false;
    }
  };

  explicit OrdinalMap(bool budgeted = true)
      : sources(ailego::ConditionalBudgetedAllocator<SourceSlice>(budgeted)),
        keys32(ailego::ConditionalBudgetedAllocator<uint32_t>(budgeted)),
        keys64(ailego::ConditionalBudgetedAllocator<uint64_t>(budgeted)),
        output_keys(ailego::ConditionalBudgetedAllocator<uint32_t>(budgeted)),
        kept_per_group(ailego::ConditionalBudgetedAllocator<size_t>(budgeted)) {
  }

  ailego::ConditionalBudgetedVector<SourceSlice> sources;
  ailego::ConditionalBudgetedVector<uint32_t> keys32;
  ailego::ConditionalBudgetedVector<uint64_t> keys64;
  ailego::ConditionalBudgetedVector<uint32_t> output_keys;
  ailego::ConditionalBudgetedVector<size_t> kept_per_group;

  size_t iterator_rank(const Source &source, size_t source_index, size_t rank,
                       GroupCache *cache = nullptr) const {
    const auto &slice = sources[source_index];
    if (slice.group_count == 0) {
      if (source.filter_blocks.empty()) {
        return rank;
      }
      size_t prev_kept = 0;
      const FilterBlock *blk =
          FindBlockByRank(source.filter_blocks, rank, &prev_kept);
      if (blk == nullptr) {
        return source.iterated_count;
      }
      size_t local_rank = rank - prev_kept;
      switch (blk->kind) {
        case FilterBlockKind::kKeptSparse16:
        case FilterBlockKind::kKeptSparse32:
        case FilterBlockKind::kKeptSparse64:
          return local_rank < blk->count ? KeptSparseOrdinalAt(*blk, local_rank)
                                         : source.iterated_count;
        case FilterBlockKind::kAllKept:
          return blk->begin_ordinal + local_rank < blk->end_ordinal
                     ? blk->begin_ordinal + local_rank
                     : source.iterated_count;
        case FilterBlockKind::kFilteredSparse: {
          const size_t local =
              FilteredSparseLocalOrdinalAt(*blk, 0, local_rank);
          return blk->begin_ordinal + local < blk->end_ordinal
                     ? blk->begin_ordinal + local
                     : source.iterated_count;
        }
        case FilterBlockKind::kRunSparse: {
          for (size_t i = 0; i < blk->count; ++i) {
            const auto run = RunAt(*blk, i);
            const size_t len = run.len();
            if (local_rank < len) {
              return blk->begin_ordinal + run.start + local_rank;
            }
            local_rank -= len;
          }
          return source.iterated_count;
        }
        case FilterBlockKind::kBitmap: {
          for (size_t word = 0; word < blk->data.size(); ++word) {
            uint64_t bits = blk->data[word];
            const size_t count =
                ailego_popcount32(static_cast<uint32_t>(bits)) +
                ailego_popcount32(static_cast<uint32_t>(bits >> 32));
            if (local_rank < count) {
              while (local_rank != 0) {
                bits &= bits - 1;
                --local_rank;
              }
              return blk->begin_ordinal + word * kBitsPerWord +
                     ailego_ctz64(bits);
            }
            local_rank -= count;
          }
          return source.iterated_count;
        }
      }
      return source.iterated_count;
    }
    size_t group_index = 0;
    size_t group_prev_kept = 0;
    size_t page_idx = 0;
    size_t block_idx = 0;
    if (cache && cache->source_index == source_index &&
        rank >= cache->group_prev_kept && rank < cache->group_end_kept) {
      group_index = cache->group_index;
      group_prev_kept = cache->group_prev_kept;
      page_idx = cache->page_idx;
      block_idx = cache->block_idx;
    } else {
      const auto group_begin_it = kept_per_group.begin() + slice.group_offset;
      const auto group_end_it = group_begin_it + slice.group_count;
      const auto group = std::upper_bound(group_begin_it, group_end_it, rank);
      if (group == group_end_it) {
        return source.iterated_count;
      }
      group_index = static_cast<size_t>(group - group_begin_it);
      group_prev_kept = group_index != 0 ? group_begin_it[group_index - 1] : 0;
      const size_t group_begin_lookup = group_index * kRankGroupSize;
      if (!LocateBlockByOrdinal(source.filter_blocks, group_begin_lookup,
                                &page_idx, &block_idx)) {
        return source.iterated_count;
      }
      if (cache) {
        cache->source_index = source_index;
        cache->group_index = group_index;
        cache->group_prev_kept = group_prev_kept;
        cache->group_end_kept = *group;
        cache->page_idx = page_idx;
        cache->block_idx = block_idx;
        cache->has_first_run = false;
      }
    }
    rank -= group_prev_kept;
    const size_t group_begin = group_index * kRankGroupSize;
    const size_t group_end = group_begin + kRankGroupSize;
    while (page_idx < source.filter_blocks.pages.size()) {
      const auto &blk = source.filter_blocks.pages[page_idx][block_idx];
      if (blk.begin_ordinal >= group_end) {
        break;
      }
      const size_t overlap_begin = std::max(group_begin, blk.begin_ordinal);
      const size_t overlap_end = std::min(group_end, blk.end_ordinal);
      switch (blk.kind) {
        case FilterBlockKind::kAllKept: {
          const size_t avail = overlap_end - overlap_begin;
          if (rank < avail) {
            return overlap_begin + rank;
          }
          rank -= avail;
          break;
        }
        case FilterBlockKind::kFilteredSparse: {
          const size_t local_lo = overlap_begin - blk.begin_ordinal;
          const size_t local_hi = overlap_end - blk.begin_ordinal;
          const size_t flt_lo =
              PackedU16LowerBound(blk, static_cast<uint16_t>(local_lo));
          const size_t flt_hi =
              PackedU16LowerBound(blk, static_cast<uint16_t>(local_hi));
          const size_t avail = (local_hi - local_lo) - (flt_hi - flt_lo);
          if (rank < avail) {
            return blk.begin_ordinal +
                   FilteredSparseLocalOrdinalAt(blk, local_lo, rank);
          }
          rank -= avail;
          break;
        }
        case FilterBlockKind::kRunSparse: {
          const size_t local_lo = overlap_begin - blk.begin_ordinal;
          const size_t local_hi = overlap_end - blk.begin_ordinal;
          const bool is_first_block = cache && page_idx == cache->page_idx &&
                                      block_idx == cache->block_idx;
          size_t start_run = 0;
          if (is_first_block && cache->has_first_run) {
            start_run = cache->first_run_idx;
          } else {
            start_run = RunLowerBound(blk, static_cast<uint16_t>(local_lo));
            if (is_first_block) {
              cache->first_run_idx = start_run;
              cache->has_first_run = true;
            }
          }
          for (size_t i = start_run; i < blk.count; ++i) {
            const auto run = RunAt(blk, i);
            if (run.start >= local_hi) {
              break;
            }
            const size_t r_lo = std::max<size_t>(local_lo, run.start);
            const size_t r_hi = std::min<size_t>(
                local_hi, static_cast<size_t>(run.end_inc) + 1);
            const size_t avail = r_hi - r_lo;
            if (rank < avail) {
              return blk.begin_ordinal + r_lo + rank;
            }
            rank -= avail;
          }
          break;
        }
        case FilterBlockKind::kBitmap: {
          const size_t local_lo = overlap_begin - blk.begin_ordinal;
          const size_t local_hi = overlap_end - blk.begin_ordinal;
          size_t word = local_lo / kBitsPerWord;
          const size_t end_word = (local_hi + kBitsPerWord - 1) / kBitsPerWord;
          while (word < end_word && word < blk.data.size()) {
            uint64_t bits = blk.data[word];
            if (word == local_lo / kBitsPerWord) {
              bits &= ~uint64_t{0} << (local_lo % kBitsPerWord);
            }
            if (word + 1 == end_word && (local_hi % kBitsPerWord) != 0) {
              bits &= (uint64_t{1} << (local_hi % kBitsPerWord)) - 1;
            }
            const size_t count =
                ailego_popcount32(static_cast<uint32_t>(bits)) +
                ailego_popcount32(static_cast<uint32_t>(bits >> 32));
            if (rank < count) {
              while (rank != 0) {
                bits &= bits - 1;
                --rank;
              }
              return blk.begin_ordinal + word * kBitsPerWord +
                     ailego_ctz64(bits);
            }
            rank -= count;
            ++word;
          }
          break;
        }
        case FilterBlockKind::kKeptSparse16:
        case FilterBlockKind::kKeptSparse32:
        case FilterBlockKind::kKeptSparse64: {
          const size_t pos = KeptSparseLowerBound(blk, overlap_begin);
          const size_t end_pos = KeptSparseLowerBound(blk, overlap_end);
          const size_t avail = end_pos > pos ? end_pos - pos : 0;
          if (rank < avail) {
            return KeptSparseOrdinalAt(blk, pos + rank);
          }
          rank -= avail;
          break;
        }
      }
      if (++block_idx >= source.filter_blocks.pages[page_idx].size()) {
        ++page_idx;
        block_idx = 0;
      }
    }
    return source.iterated_count;
  }
};

int MergedProviderIndexHolder::acquire_ordinal_map(
    std::shared_ptr<const OrdinalMap> *out) {
  if (!out) return IndexError_InvalidArgument;
  std::lock_guard<std::mutex> lock(ordinal_mutex_);
  if (status() != 0) return status();
  if (auto existing = ordinal_map_.lock()) {
    *out = std::move(existing);
    return 0;
  }
  try {
    auto map = std::make_shared<OrdinalMap>(budget_memory_);
    const int ret = build_ordinal_map(*map, ordinal_map_built_);
    if (ret != 0 || canceled()) {
      const int error = ret != 0 ? ret : IndexError_Canceled;
      if (!IsRetryableReadError(error)) {
        set_status(error);
      }
      return error;
    }
    ordinal_map_ = map;
    ordinal_map_built_ = true;
    *out = std::move(map);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    set_status(IndexError_Runtime);
  }
  return status();
}

int MergedProviderIndexHolder::build_ordinal_map(OrdinalMap &map,
                                                 bool verify_all_sources) {
  if (sources_.size() > map.sources.max_size()) return IndexError_Overflow;
  map.sources.reserve(sources_.size());

  size_t total_keys32 = 0;
  size_t total_keys64 = 0;
  size_t total_output_keys = 0;
  size_t total_groups = 0;
  size_t source_begin = 0;
  auto plan_key_slice = [&](OrdinalMap::SourceSlice *slice, bool wide_keys,
                            size_t retained) -> bool {
    slice->use_keys = true;
    slice->wide_keys = wide_keys;
    if (wide_keys) {
      if (retained > std::numeric_limits<size_t>::max() - total_keys64) {
        return false;
      }
      slice->key_offset = total_keys64;
      total_keys64 += retained;
    } else {
      if (retained > std::numeric_limits<size_t>::max() - total_keys32) {
        return false;
      }
      slice->key_offset = total_keys32;
      total_keys32 += retained;
    }
    return true;
  };
  for (size_t index = 0; index < sources_.size(); ++index) {
    if (canceled()) return IndexError_Canceled;
    const auto &source = sources_[index];
    const size_t retained = source.output_end - source_begin;
    source_begin = source.output_end;

    OrdinalMap::SourceSlice slice{};
    if (retained == 0) {
      map.sources.push_back(slice);
      continue;
    }
    if (source.has_retained_nulls) {
      slice.output_key_offset = total_output_keys;
      total_output_keys += retained;
    }
    if (!source.consecutive_keys) {
      if (!plan_key_slice(&slice, source.has_wide_keys, retained)) {
        return IndexError_Overflow;
      }
    } else if (retained < source.iterated_count) {
      if (!source.needs_rank_index) {
        // Compact sparse, all-kept, and small-run blocks already map
        // rank -> ordinal directly without allocating an extra table.
      } else {
        const size_t num_groups = source.iterated_count / kRankGroupSize +
                                  (source.iterated_count % kRankGroupSize != 0);
        // Pick the smaller representation now that the filtered count is known:
        // per-row keys (4 B or 8 B by actual key width) win under high filter
        // rates, group rank tables win under low filter rates.
        const size_t key_bytes =
            source.has_wide_keys ? sizeof(uint64_t) : sizeof(uint32_t);
        const bool keys_not_larger =
            retained <= std::numeric_limits<size_t>::max() / key_bytes &&
            num_groups <= std::numeric_limits<size_t>::max() / sizeof(size_t) &&
            retained * key_bytes <= num_groups * sizeof(size_t);
        if (keys_not_larger) {
          if (!plan_key_slice(&slice, source.has_wide_keys, retained)) {
            return IndexError_Overflow;
          }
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

  if (total_keys32 > map.keys32.max_size() ||
      total_keys64 > map.keys64.max_size() ||
      total_output_keys > map.output_keys.max_size() ||
      total_groups > map.kept_per_group.max_size()) {
    return IndexError_Overflow;
  }
  if (total_keys32 > 0 || total_keys64 > 0) {
    try {
      if (total_keys32 > 0) map.keys32.reserve(total_keys32);
      if (total_keys64 > 0) map.keys64.reserve(total_keys64);
    } catch (const std::bad_alloc &) {
      // Release any capacity already allocated by either key buffer before
      // dropping optional per-row key slices for consecutive-key sources and
      // retrying with only mandatory non-consecutive-key slices.
      ailego::ConditionalBudgetedVector<uint32_t>(map.keys32.get_allocator())
          .swap(map.keys32);
      ailego::ConditionalBudgetedVector<uint64_t>(map.keys64.get_allocator())
          .swap(map.keys64);
      size_t required_keys32 = 0;
      size_t required_keys64 = 0;
      size_t req_source_begin = 0;
      for (size_t i = 0; i < sources_.size(); ++i) {
        const size_t retained = sources_[i].output_end - req_source_begin;
        req_source_begin = sources_[i].output_end;
        auto &slice = map.sources[i];
        if (!slice.use_keys) continue;
        if (sources_[i].consecutive_keys) {
          slice.use_keys = false;
          slice.wide_keys = false;
          slice.key_offset = 0;
        } else if (slice.wide_keys) {
          slice.key_offset = required_keys64;
          required_keys64 += retained;
        } else {
          slice.key_offset = required_keys32;
          required_keys32 += retained;
        }
      }
      if (required_keys32 == total_keys32 && required_keys64 == total_keys64) {
        throw;
      }
      total_keys32 = required_keys32;
      total_keys64 = required_keys64;
      if (total_keys32 > 0) map.keys32.reserve(total_keys32);
      if (total_keys64 > 0) map.keys64.reserve(total_keys64);
    }
  }
  map.output_keys.reserve(total_output_keys);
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

  auto push_key = [&](const OrdinalMap::SourceSlice &slice,
                      uint64_t key) -> bool {
    if (slice.wide_keys) {
      if (map.keys64.size() >= total_keys64) return false;
      map.keys64.push_back(key);
      return true;
    }
    if (key > std::numeric_limits<uint32_t>::max() ||
        map.keys32.size() >= total_keys32) {
      return false;
    }
    map.keys32.push_back(static_cast<uint32_t>(key));
    return true;
  };

  source_begin = 0;
  for (size_t index = 0; index < sources_.size(); ++index) {
    if (canceled()) return IndexError_Canceled;
    const auto &source = sources_[index];
    const size_t retained = source.output_end - source_begin;
    source_begin = source.output_end;
    const auto &slice = map.sources[index];

    if (slice.use_keys && source.consecutive_keys) {
      size_t pushed = 0;
      for (const auto &page : source.filter_blocks.pages) {
        for (const auto &block : page) {
          if (canceled()) return IndexError_Canceled;
          switch (block.kind) {
            case FilterBlockKind::kKeptSparse16:
            case FilterBlockKind::kKeptSparse32:
            case FilterBlockKind::kKeptSparse64:
              for (size_t k = 0; k < block.count; ++k) {
                const size_t ordinal = KeptSparseOrdinalAt(block, k);
                if (ordinal >= source.iterated_count ||
                    !push_key(slice, source.first_key + ordinal)) {
                  return IndexError_Mismatch;
                }
                ++pushed;
              }
              break;
            case FilterBlockKind::kAllKept:
              for (size_t ordinal = block.begin_ordinal;
                   ordinal < block.end_ordinal; ++ordinal) {
                // Adjacent all-kept chunks can be merged into one long block.
                if (ordinal % kFilterChunkOrdinals == 0 && canceled()) {
                  return IndexError_Canceled;
                }
                if (ordinal >= source.iterated_count ||
                    !push_key(slice, source.first_key + ordinal)) {
                  return IndexError_Mismatch;
                }
                ++pushed;
              }
              break;
            case FilterBlockKind::kFilteredSparse: {
              size_t flt_idx = 0;
              for (size_t ordinal = block.begin_ordinal;
                   ordinal < block.end_ordinal; ++ordinal) {
                const size_t local = ordinal - block.begin_ordinal;
                if (flt_idx < block.count &&
                    PackedU16At(block, flt_idx) == local) {
                  ++flt_idx;
                  continue;
                }
                if (ordinal >= source.iterated_count ||
                    !push_key(slice, source.first_key + ordinal)) {
                  return IndexError_Mismatch;
                }
                ++pushed;
              }
              break;
            }
            case FilterBlockKind::kRunSparse: {
              for (size_t i = 0; i < block.count; ++i) {
                const auto run = RunAt(block, i);
                for (size_t loc = run.start; loc <= run.end_inc; ++loc) {
                  const size_t ordinal = block.begin_ordinal + loc;
                  if (ordinal >= source.iterated_count ||
                      !push_key(slice, source.first_key + ordinal)) {
                    return IndexError_Mismatch;
                  }
                  ++pushed;
                }
              }
              break;
            }
            case FilterBlockKind::kBitmap:
              for (size_t word = 0; word < block.data.size(); ++word) {
                uint64_t bits = block.data[word];
                while (bits != 0) {
                  const size_t ordinal = block.begin_ordinal +
                                         word * kBitsPerWord +
                                         ailego_ctz64(bits);
                  if (ordinal >= source.iterated_count ||
                      !push_key(slice, source.first_key + ordinal)) {
                    return IndexError_Mismatch;
                  }
                  ++pushed;
                  bits &= bits - 1;
                }
              }
              break;
          }
        }
      }
      if (pushed != retained) return IndexError_Mismatch;
    } else if (slice.use_keys) {
      IndexProvider::Pointer provider;
      if (const int ret = acquire_provider(index, true, &provider); ret != 0) {
        return ret;
      }
      IndexProvider::Iterator::Pointer iter;
      if (const int ret = create_source_iterator(index, provider, &iter);
          ret != 0) {
        return ret;
      }
      size_t ordinal = 0;
      size_t pushed = 0;
      size_t output_key = source.output_slot_base;
      KeySeqHash key_hash;
      for (; iter->is_valid(); iter->next(), ++ordinal) {
        if (iter->status() != 0) return iter->status();
        if (canceled()) return IndexError_Canceled;
        if (ordinal >= source.iterated_count) return IndexError_Mismatch;
        const uint64_t key = iter->key();
        if (iter->status() != 0) return iter->status();
        key_hash.update(ordinal, key);
        if (keep(index, ordinal)) {
          if (!output_base_ || key != UINT64_MAX) {
            if (!push_key(slice, key)) return IndexError_Mismatch;
            if (source.has_retained_nulls)
              map.output_keys.push_back(static_cast<uint32_t>(output_key));
            ++pushed;
          }
          ++output_key;
        }
      }
      if (iter->status() != 0) return iter->status();
      if (ordinal != source.iterated_count || pushed != retained ||
          !key_hash.matches(source)) {
        return IndexError_Mismatch;
      }
    } else if (slice.group_count > 0) {
      size_t running_kept = 0;
      size_t page_pos = 0;
      size_t block_pos = 0;
      size_t item_pos = 0;
      auto advance_block = [&]() {
        item_pos = 0;
        if (++block_pos >= source.filter_blocks.pages[page_pos].size()) {
          ++page_pos;
          block_pos = 0;
        }
      };
      for (size_t group = 0; group < slice.group_count; ++group) {
        if (canceled()) return IndexError_Canceled;
        const size_t group_begin = group * kRankGroupSize;
        const size_t group_end = group_begin + kRankGroupSize;
        while (page_pos < source.filter_blocks.pages.size()) {
          const auto &block = source.filter_blocks.pages[page_pos][block_pos];
          if (block.begin_ordinal >= group_end) {
            break;
          }
          if (block.end_ordinal <= group_begin) {
            advance_block();
            continue;
          }
          const size_t overlap_begin =
              std::max(group_begin, block.begin_ordinal);
          const size_t overlap_end = std::min(group_end, block.end_ordinal);
          switch (block.kind) {
            case FilterBlockKind::kAllKept:
              running_kept += overlap_end - overlap_begin;
              break;
            case FilterBlockKind::kFilteredSparse: {
              size_t group_filtered = 0;
              while (item_pos < block.count &&
                     block.begin_ordinal + PackedU16At(block, item_pos) <
                         overlap_end) {
                if (block.begin_ordinal + PackedU16At(block, item_pos) >=
                    overlap_begin) {
                  ++group_filtered;
                }
                ++item_pos;
              }
              running_kept += (overlap_end - overlap_begin) - group_filtered;
              break;
            }
            case FilterBlockKind::kRunSparse: {
              const size_t local_lo = overlap_begin - block.begin_ordinal;
              const size_t local_hi = overlap_end - block.begin_ordinal;
              while (item_pos < block.count) {
                const auto run = RunAt(block, item_pos);
                if (static_cast<size_t>(run.end_inc) + 1 <= local_lo) {
                  ++item_pos;
                  continue;
                }
                if (run.start >= local_hi) {
                  break;
                }
                const size_t r_lo = std::max<size_t>(local_lo, run.start);
                const size_t r_hi = std::min<size_t>(
                    local_hi, static_cast<size_t>(run.end_inc) + 1);
                running_kept += r_hi - r_lo;
                if (static_cast<size_t>(run.end_inc) + 1 <= local_hi) {
                  ++item_pos;
                } else {
                  break;
                }
              }
              break;
            }
            case FilterBlockKind::kBitmap: {
              const size_t local_lo = overlap_begin - block.begin_ordinal;
              const size_t local_hi = overlap_end - block.begin_ordinal;
              size_t word = local_lo / kBitsPerWord;
              const size_t end_word =
                  (local_hi + kBitsPerWord - 1) / kBitsPerWord;
              while (word < end_word && word < block.data.size()) {
                uint64_t bits = block.data[word];
                if (word == local_lo / kBitsPerWord) {
                  bits &= ~uint64_t{0} << (local_lo % kBitsPerWord);
                }
                if (word + 1 == end_word && (local_hi % kBitsPerWord) != 0) {
                  bits &= (uint64_t{1} << (local_hi % kBitsPerWord)) - 1;
                }
                running_kept +=
                    ailego_popcount32(static_cast<uint32_t>(bits)) +
                    ailego_popcount32(static_cast<uint32_t>(bits >> 32));
                ++word;
              }
              break;
            }
            case FilterBlockKind::kKeptSparse16:
            case FilterBlockKind::kKeptSparse32:
            case FilterBlockKind::kKeptSparse64:
              while (item_pos < block.count &&
                     KeptSparseOrdinalAt(block, item_pos) < overlap_end) {
                ++running_kept;
                ++item_pos;
              }
              break;
          }
          if (block.end_ordinal <= group_end) {
            advance_block();
          } else {
            break;
          }
        }
        map.kept_per_group.push_back(running_kept);
      }
      if (running_kept != retained) return IndexError_Mismatch;
    }
    if ((verify_all_sources || (output_base_ && !source.consecutive_keys)) &&
        !(slice.use_keys && !source.consecutive_keys)) {
      IndexProvider::Pointer provider;
      if (const int ret = acquire_provider(index, true, &provider); ret != 0)
        return ret;
      if (const int ret = validate_source_keys(index, provider); ret != 0)
        return ret;
    }
  }
  return (map.keys32.size() == total_keys32 &&
          map.keys64.size() == total_keys64 &&
          map.output_keys.size() == total_output_keys &&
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
        slice.use_keys
            ? (slice.wide_keys ? map_->keys64[slice.key_offset + rank]
                               : static_cast<uint64_t>(
                                     map_->keys32[slice.key_offset + rank]))
            : source.first_key + map_->iterator_rank(source, source_index_,
                                                     rank, &group_cache_);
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
    *key = source.has_retained_nulls
               ? map_->output_keys[slice.output_key_offset + rank]
               : source.output_slot_base + rank;
    return 0;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory);
  }

  void reset() override {
    block_ = {};
    provider_.reset();
    source_index_ = std::numeric_limits<size_t>::max();
    group_cache_.reset();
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
    IndexProvider::Pointer provider;
    if (const int ret =
            owner_->acquire_provider(source_index_, true, &provider);
        ret != 0) {
      return ret;
    }
    provider_ = std::move(provider);
    return 0;
  }

  int fail(int status) {
    block_ = {};
    if (!IsRetryableReadError(status)) {
      owner_->set_status(status);
    }
    return status;
  }

  MergedProviderIndexHolder *owner_;
  std::shared_ptr<const OrdinalMap> map_;
  IndexProvider::Pointer provider_{};
  IndexStorage::MemoryBlock block_{};
  size_t source_index_{std::numeric_limits<size_t>::max()};
  size_t source_begin_{0};
  OrdinalMap::GroupCache group_cache_{};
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
  std::shared_ptr<const OrdinalMap> map;
  int ret = acquire_ordinal_map(&map);
  if (ret != 0) {
    if (!IsRetryableReadError(ret)) set_status(ret);
    return ret;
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
  auto owners = std::make_shared<
      ailego::ConditionalBudgetedVector<std::shared_ptr<const void>>>(
      ailego::ConditionalBudgetedAllocator<std::shared_ptr<const void>>(
          budget_memory_));
  owners->reserve(sources_.size());
  for (size_t i = 0; i < sources_.size(); ++i) {
    if (canceled()) {
      set_status(IndexError_Canceled);
      return status();
    }
    IndexProvider::Pointer provider;
    if (const int ret = acquire_provider(i, true, &provider); ret != 0) {
      return ret;
    }
    std::shared_ptr<const void> owner;
    int ret = RetainProviderData(provider, &owner);
    if (ret == IndexError_NotImplemented) return ret;
    if (ret != 0) {
      if (!IsRetryableReadError(ret)) set_status(ret);
      return ret;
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
    if (!check_layout) {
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
      continue;
    }

    IndexProvider::Pointer provider;
    if (const int ret = acquire_provider(i, true, &provider); ret != 0) {
      return ret;
    }
    if (output_base_ && !sources_[i].consecutive_keys) {
      if (const int ret = validate_source_keys(i, provider); ret != 0) {
        if (ret != IndexError_NoMemory) set_status(ret);
        return ret;
      }
    }
  }
  return 0;
}

int MergedProviderIndexHolder::validate_source_keys(
    size_t index, const IndexProvider::Pointer &provider) {
  IndexProvider::Iterator::Pointer iter;
  if (const int ret = create_source_iterator(index, provider, &iter); ret != 0)
    return ret;
  const auto &source = sources_[index];
  size_t ordinal = 0;
  KeySeqHash key_hash;
  for (; iter->is_valid(); iter->next(), ++ordinal) {
    if (iter->status() != 0) return iter->status();
    if (canceled()) return IndexError_Canceled;
    if (ordinal >= source.iterated_count) return IndexError_Mismatch;
    const uint64_t key = iter->key();
    if (iter->status() != 0) return iter->status();
    key_hash.update(ordinal, key);
  }
  if (iter->status() != 0) return iter->status();
  return ordinal == source.iterated_count && key_hash.matches(source)
             ? 0
             : IndexError_Mismatch;
}

MergedProviderIndexHolder::MergedProviderIndexHolder(
    IndexQueryMeta output_meta, std::vector<Source> sources,
    ailego::MemoryReservation source_memory, bool prefer_ordinal_reads,
    bool budget_memory, std::optional<uint32_t> output_base)
    : output_meta_(output_meta),
      source_memory_(std::move(source_memory)),
      prefer_ordinal_reads_(prefer_ordinal_reads),
      budget_memory_(budget_memory),
      output_base_(output_base) {
  // Reducers reserve before constructing the directory; direct callers hand
  // over a caller-owned vector, whose capacity becomes ours at this boundary.
  if (budget_memory_ && !source_memory_.bytes())
    source_memory_.add_array(sources.capacity(), sizeof(Source));
  sources_ = std::move(sources);
  for (auto &source : sources_) {
    source.filter_blocks.set_budgeted(budget_memory_);
  }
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
  size_t kept_slots = output_base_.value_or(0);
  const auto input = output_base_ ? MergeSlot::Input::kDocumentSlots
                                  : MergeSlot::Input::kNativeValues;
  // Fixed 2 KiB stack scratch buffer reused across all sources and 16K chunks
  // in this init() call so every chunk is committed once at exact minimum
  // incremental budgeted cost without mid-chunk guessing or overlap.
  uint64_t chunk_bits[kFilterChunkWords];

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

    IndexProvider::Pointer provider;
    if (const int ret = this->acquire_provider(source_index, false, &provider);
        ret != 0) {
      this->set_status(ret);
      return this->status();
    }
    const auto source_span =
        output_base_ ? provider->slot_count() : provider->count();
    source.provider_count = source_span;
    if (source_span > std::numeric_limits<uint64_t>::max() - logical_id_base) {
      this->set_status(IndexError_Overflow);
      return this->status();
    }

    source.logical_id_base = logical_id_base;
    source.output_slot_base = output_base_ ? kept_slots : count_;
    source.filter_blocks.clear();
    source.wide_ordinals = source_span > std::numeric_limits<uint32_t>::max();
    source.has_wide_keys = false;
    source.needs_rank_index = false;
    size_t source_kept = 0;
    size_t chunk_begin = 0;
    size_t chunk_kept = 0;
    size_t chunk_runs = 0;
    size_t chunk_first_kept = 0;
    size_t chunk_last_kept = 0;
    bool prev_kept = false;

    IndexProvider::Iterator::Pointer iter;
    if (const int ret =
            this->create_source_iterator(source_index, provider, &iter);
        ret != 0) {
      this->set_status(ret);
      return this->status();
    }

    source.consecutive_keys = true;
    KeySeqHash key_hash;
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
      MergeSlot slot;
      if (const int ret =
              slot.read(*iter, ordinal, source.logical_id_base, input);
          ret != 0) {
        this->set_status(ret);
        return this->status();
      }
      const uint64_t key = slot.key;
      key_hash.update(ordinal, key);

      if (ordinal == 0) source.first_key = key;
      if (source.consecutive_keys && (slot.is_null || key < ordinal ||
                                      key - ordinal != source.first_key)) {
        source.consecutive_keys = false;
      }
      const bool keep_item = !has_filter_ || !filter(slot.filter_id);
      if (has_filter_) {
        if (!source.wide_ordinals &&
            ordinal > std::numeric_limits<uint32_t>::max()) {
          this->set_status(IndexError_Mismatch);
          return this->status();
        }
        const size_t local_ordinal = ordinal - chunk_begin;
        if (local_ordinal % kBitsPerWord == 0) {
          chunk_bits[local_ordinal / kBitsPerWord] = 0;
        }
        if (keep_item) {
          chunk_bits[local_ordinal / kBitsPerWord] |=
              uint64_t{1} << (local_ordinal % kBitsPerWord);
          if (chunk_kept == 0) {
            chunk_first_kept = local_ordinal;
          }
          chunk_last_kept = local_ordinal;
          ++chunk_kept;
          if (!prev_kept) {
            ++chunk_runs;
          }
        }
        prev_kept = keep_item;
      }
      if (keep_item && output_base_) {
        if (kept_slots == UINT32_MAX) {
          set_status(IndexError_Overflow);
          return status();
        }
        ++kept_slots;
      }
      if (keep_item && slot.is_null) {
        source.has_retained_nulls = true;
        ++source_kept;
      } else if (keep_item) {
        if (key > std::numeric_limits<uint32_t>::max()) {
          source.has_wide_keys = true;
        }
        if (!data_validated) {
          // NULL slots have no payload to decode. Check the first retained
          // value before interpreting any bytes in the output layout.
          if (!source.need_revert &&
              (provider->data_type() != output_meta_.data_type() ||
               provider->dimension() != output_meta_.dimension() ||
               provider->element_size() != output_meta_.element_size())) {
            set_status(IndexError_Mismatch);
            return status();
          }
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
            int ret = DecodeRow(source, source_data, element_size(),
                                budget_memory_, decoded);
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
      if (has_filter_ && ordinal - chunk_begin + 1 == kFilterChunkOrdinals) {
        CommitChunkFilter(&source, chunk_begin, kFilterChunkOrdinals,
                          chunk_bits, chunk_kept, chunk_runs, chunk_first_kept,
                          chunk_last_kept, source_kept);
        chunk_begin = ordinal + 1;
        chunk_kept = 0;
        chunk_runs = 0;
        prev_kept = false;
      }
    }
    if (iter->status() != 0) {
      this->set_status(iter->status());
      return this->status();
    }
    if (has_filter_ && ordinal > chunk_begin) {
      CommitChunkFilter(&source, chunk_begin, ordinal - chunk_begin, chunk_bits,
                        chunk_kept, chunk_runs, chunk_first_kept,
                        chunk_last_kept, source_kept);
    }
    if (output_base_ && ordinal != source_span) {
      set_status(IndexError_Mismatch);
      return status();
    }
    source.iterated_count = ordinal;
    source.output_end = count_;
    source.key_seq_hash_lo = key_hash.lo;
    source.key_seq_hash_hi = key_hash.hi;
    logical_id_base += source_span;
  }

  set_slot_count(output_base_ ? kept_slots : count_);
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
    --fail_create;
    return IndexError_NoMemory;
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

int MergedProviderIndexHolder::acquire_provider(
    size_t source_index, bool validate_planned_count,
    IndexProvider::Pointer *out_provider) {
  if (out_provider) *out_provider = nullptr;
  if (source_index >= sources_.size()) {
    this->set_status(IndexError_OutOfRange);
    return status();
  }

  const auto &source = sources_[source_index];
  if (!source.owner) {
    this->set_status(IndexError_InvalidArgument);
    return status();
  }
  if (!source_session_active(source_index)) {
    LOG_ERROR("Source index session is no longer active, source=%zu",
              source_index);
    this->set_status(IndexError_NoReady);
    return IndexError_NoReady;
  }

  IndexProvider::Pointer provider;
  try {
    provider = source.owner->create_provider();
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }
  if (!provider) {
    if (!source_session_active(source_index)) {
      LOG_ERROR("Source index session is no longer active, source=%zu",
                source_index);
      this->set_status(IndexError_NoReady);
      return IndexError_NoReady;
    }
    if (source.session_active) {
      // The owning Index session is still active; under the pointer-only
      // create_provider() interface treat a null return from supported merge
      // sources (e.g. new (std::nothrow) OOM) as retryable instead of
      // permanently poisoning the holder status.
      return IndexError_NoMemory;
    }
    LOG_ERROR("Failed to create source provider, source=%zu", source_index);
    this->set_status(IndexError_Runtime);
    return status();
  }

  if (provider->data_type() != source.provider_meta.data_type() ||
      provider->dimension() != source.provider_meta.dimension() ||
      provider->element_size() != source.provider_meta.element_size()) {
    LOG_ERROR("Source provider meta changed, source=%zu", source_index);
    this->set_status(IndexError_Mismatch);
    return status();
  }

  if (source.quantizer &&
      (provider->data_type() != source.quantizer->meta().data_type() ||
       provider->dimension() != source.quantizer->meta().dimension() ||
       provider->element_size() != source.quantizer->meta().element_size())) {
    LOG_ERROR("Source provider meta does not match quantizer, source=%zu",
              source_index);
    this->set_status(IndexError_Mismatch);
    return status();
  }

  if (validate_planned_count &&
      (output_base_ ? provider->slot_count() : provider->count()) !=
          source.provider_count) {
    LOG_ERROR("Source provider count changed after filter planning, source=%zu",
              source_index);
    this->set_status(IndexError_Mismatch);
    return status();
  }

  if (out_provider) *out_provider = std::move(provider);
  return 0;
}

int MergedProviderIndexHolder::create_source_iterator(
    size_t source_index, const IndexProvider::Pointer &provider,
    IndexProvider::Iterator::Pointer *out_iter) {
  if (out_iter) *out_iter = nullptr;
  if (source_index >= sources_.size()) {
    this->set_status(IndexError_OutOfRange);
    return status();
  }
  if (!provider) {
    this->set_status(IndexError_InvalidArgument);
    return status();
  }
  if (!source_session_active(source_index)) {
    LOG_ERROR("Source index session is no longer active, source=%zu",
              source_index);
    this->set_status(IndexError_NoReady);
    return IndexError_NoReady;
  }

  IndexProvider::Iterator::Pointer iter;
  int iter_ret = 0;
  try {
    if (output_base_) {
      iter = provider->create_slot_iterator();
      if (!iter) iter_ret = IndexError_Runtime;
    } else {
      iter_ret = CreateHolderIterator(provider.get(), &iter);
    }
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }
  if (iter_ret != 0) {
    if (!source_session_active(source_index)) {
      LOG_ERROR("Source index session is no longer active, source=%zu",
                source_index);
      this->set_status(IndexError_NoReady);
      return IndexError_NoReady;
    }
    if (iter_ret == IndexError_NoMemory) {
      return IndexError_NoMemory;
    }
    if (sources_[source_index].session_active &&
        iter_ret == IndexError_Runtime) {
      // Same compatibility rule as acquire_provider(): an active owning Index
      // session treats a null iterator (e.g. new (std::nothrow) OOM) as
      // retryable without poisoning holder status_.
      return IndexError_NoMemory;
    }
    LOG_ERROR("Failed to create source provider iterator, source=%zu",
              source_index);
    this->set_status(iter_ret);
    return status();
  }

  if (out_iter) *out_iter = std::move(iter);
  return 0;
}

bool MergedProviderIndexHolder::keep(size_t source_index,
                                     size_t ordinal) const {
  if (!has_filter_) {
    return true;
  }
  const auto &source = sources_[source_index];
  size_t page_idx = 0;
  size_t block_idx = 0;
  if (!LocateBlockByOrdinal(source.filter_blocks, ordinal, &page_idx,
                            &block_idx)) {
    return false;
  }
  const auto &blk = source.filter_blocks.pages[page_idx][block_idx];
  if (ordinal < blk.begin_ordinal) {
    return false;
  }
  switch (blk.kind) {
    case FilterBlockKind::kKeptSparse16:
    case FilterBlockKind::kKeptSparse32:
    case FilterBlockKind::kKeptSparse64: {
      const size_t pos = KeptSparseLowerBound(blk, ordinal);
      return pos < blk.count && KeptSparseOrdinalAt(blk, pos) == ordinal;
    }
    case FilterBlockKind::kAllKept:
      return true;
    case FilterBlockKind::kFilteredSparse: {
      const uint16_t local = static_cast<uint16_t>(ordinal - blk.begin_ordinal);
      const size_t pos = PackedU16LowerBound(blk, local);
      return !(pos < blk.count && PackedU16At(blk, pos) == local);
    }
    case FilterBlockKind::kRunSparse: {
      const uint16_t local = static_cast<uint16_t>(ordinal - blk.begin_ordinal);
      const size_t pos = RunLowerBound(blk, local);
      return pos < blk.count && RunAt(blk, pos).start <= local;
    }
    case FilterBlockKind::kBitmap: {
      const size_t local = ordinal - blk.begin_ordinal;
      const size_t word = local / kBitsPerWord;
      return word < blk.data.size() &&
             ((blk.data[word] >> (local % kBitsPerWord)) & uint64_t{1}) != 0;
    }
  }
  return false;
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
