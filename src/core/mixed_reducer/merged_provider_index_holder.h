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

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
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
    // Decode with the quantizer (preferred) or the legacy reformer.
    bool need_revert{false};

    struct FilterChunk {
      size_t chunk_index{0};
      // Inclusive running count of kept rows across stored chunks [0..this].
      size_t cumulative_kept{0};
      // When use_bits is true, holds chunk bitmap words; otherwise holds
      // packed sorted uint16_t local offsets (4 per uint64_t word).
      ailego::BudgetedVector<uint64_t> data{};
      uint16_t sparse_count{0};
      bool use_bits{false};

      FilterChunk() = default;
      FilterChunk(const FilterChunk &) = default;
      FilterChunk &operator=(const FilterChunk &) = default;
      FilterChunk(FilterChunk &&) noexcept = default;
      FilterChunk &operator=(FilterChunk &&) noexcept = default;
    };

    // Filled by init() and consumed by each merged iterator.
    uint64_t logical_id_base{0};
    size_t provider_count{0};
    size_t iterated_count{0};
    // Flat sorted list of kept ordinals while total kept rows stay small
    // (avoids any per-chunk directory overhead on large high-filter inputs).
    ailego::BudgetedVector<size_t> sparse_ordinals{};
    // Non-empty per-chunk filter decisions once kept rows exceed the flat
    // threshold. Completely filtered chunks allocate no directory entry, and
    // each stored chunk independently promotes from packed uint16_t offsets to
    // a bounded bitmap, capping dual-representation overlap to one chunk.
    ailego::BudgetedVector<FilterChunk> filter_chunks{};
    bool use_filter_chunks{false};
    bool has_bitmap_chunk{false};
    // Exclusive merged end. Consecutive keys use the unfiltered rank.
    size_t output_end{0};
    bool consecutive_keys{false};
    uint64_t first_key{0};
  };

  MergedProviderIndexHolder(IndexQueryMeta output_meta,
                            std::vector<Source> sources,
                            ailego::MemoryReservation source_memory = {},
                            bool prefer_ordinal_reads = false);

  //! Scan source keys once, cache the filter decisions and calculate count.
  int init(const IndexFilter &filter, std::atomic<bool> *stop_flag = nullptr);

  size_t count() const override;
  size_t dimension() const override;
  IndexMeta::DataType data_type() const override;
  size_t element_size() const override;
  bool multipass() const override;
  IndexHolder::Iterator::Pointer create_iterator() override;
  int create_sequential_iterator(
      IndexHolder::Iterator::Pointer *iter) override;
  bool reads_external_source() const override {
    return true;
  }
  int create_ordinal_reader(
      OrdinalAccessHolder::Reader::Pointer *reader) override;
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override;
  int validate_stable_data(bool check_layout = true) override;

  size_t filtered_count() const;
  int status() const;

  // The reducer clears this after synchronous train/build finishes because a
  // provider-backed IVF builder may retain the holder until a later dump call.
  void set_stop_flag(std::atomic<bool> *stop_flag);

 private:
  class Iterator;
  class OrdinalReader;
  struct OrdinalMap;

  int prepare_ordinal_map();
  int build_ordinal_map(OrdinalMap &map);

  IndexProvider::Pointer acquire_provider(size_t source_index,
                                          bool validate_planned_count);
  bool keep(size_t source_index, size_t ordinal) const;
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
  std::mutex ordinal_mutex_;
  std::shared_ptr<OrdinalMap> ordinal_map_;
  std::atomic<int> status_{0};
  std::atomic<bool> *stop_flag_{nullptr};
};

}  // namespace core
}  // namespace zvec
