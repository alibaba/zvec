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

#include <optional>
#include <string>
#include <vector>
#include <ailego/parallel/lock.h>
#include <ailego/parallel/multi_thread_list.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_reducer.h>
#include <zvec/core/framework/index_reformer.h>
#include <zvec/core/framework/index_searcher.h>
#include <zvec/core/framework/index_streamer.h>
#include "mixed_reducer_params.h"

namespace zvec {
namespace core {

class MergedProviderIndexHolder;

class MixedStreamerReducer : public IndexStreamerReducer,
                             public SourceSessionStreamerReducer {
 public:
  //! Constructor
  MixedStreamerReducer() = default;

  //! Initialize Reducer
  int init(const ailego::Params &params) override;

  //! Cleanup Reducer
  int cleanup() override;

  //! Reduce operator (with filter)
  int reduce(const IndexFilter &filter) override;

  //! Dump index by dumper
  int dump(const IndexDumper::Pointer &dumper) override;

 public:  // StreamerReducer's unique methods
  int set_target_streamer_wiht_info(
      const IndexBuilder::Pointer builder,
      const IndexStreamer::Pointer streamer,
      const IndexConverter::Pointer converter,
      const IndexReformer::Pointer reformer,
      const IndexQueryMeta &original_query_meta,
      const std::shared_ptr<zvec::turbo::Quantizer> &quantizer =
          nullptr) override;
  // feed_streamer
  int feed_streamer_with_reformer(IndexStreamer::Pointer streamer,
                                  const IndexReformer::Pointer reformer,
                                  const std::shared_ptr<zvec::turbo::Quantizer>
                                      &quantizer = nullptr) override;
  int feed_streamer_with_reformer_session(
      IndexStreamer::Pointer streamer, const IndexReformer::Pointer &reformer,
      const std::shared_ptr<zvec::turbo::Quantizer> &quantizer,
      const std::shared_ptr<const std::atomic<bool>> &session_active) override;

  int feed_streamer(
      IndexStreamer::Pointer streamer, const IndexReformer::Pointer &reformer,
      const std::shared_ptr<zvec::turbo::Quantizer> &quantizer,
      const std::shared_ptr<const std::atomic<bool>> &session_active,
      bool slots_only);

  int plan_builder_merge(const IndexFilter &filter);
  const std::shared_ptr<MergedProviderIndexHolder> &merged_holder() const {
    return merged_holder_;
  }

  void set_document_slots(uint32_t base) {
    document_output_base_ = base;
  }
  void set_merged_holder(std::shared_ptr<MergedProviderIndexHolder> holder) {
    merged_holder_ = std::move(holder);
  }

 private:
  bool reads_during_dump() const;
  bool cancelled() const {
    return stop_flag_ && stop_flag_->load(std::memory_order_relaxed);
  }

  int reduce_with_builder(const IndexFilter &filter);
  template <typename Provider, typename Emit>
  int read_slots(size_t source_index, Provider &provider,
                 const IndexFilter &filter, uint64_t id_offset,
                 uint32_t *next_id, Emit emit);
  int read_vectors(size_t source_index, IndexProvider &provider,
                   const IndexFilter &filter, uint64_t id_offset,
                   uint32_t *next_id);
  int read_vectors(size_t source_index, IndexSparseProvider &provider,
                   const IndexFilter &filter, uint64_t id_offset,
                   uint32_t *next_id);
  void add_vec(int *result);
  void add_sparse_vec(int *result);

  int index_build(IndexHolder::Pointer target_holder);

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

 private:
  enum State {
    STATE_UNINITED,
    STATE_INITED,
    STATE_STREAMER_SET,
    STATE_FEED,
    STATE_REDUCE
  };

  std::optional<uint32_t> document_output_base_;
  bool is_sparse_{false};

  Stats stats_{};
  State state_{STATE_UNINITED};

  size_t num_of_add_threads_{0};
  // Only retained values enter a write queue. The reader assigns their IDs.
  struct VectorItem {
    uint32_t id;
    std::string data;
    bool needs_convert;
  };
  struct SparseVectorItem {
    uint32_t id;
    std::vector<uint32_t> indices;
    std::string values;
    bool needs_convert;
  };
  ailego::MultiThreadList<VectorItem> mt_list_;
  ailego::MultiThreadList<SparseVectorItem> sparse_mt_list_;


  ailego::Params params_;
  IndexStreamer::Pointer target_streamer_{nullptr};
  IndexReformer::Pointer target_streamer_reformer_{nullptr};
  std::shared_ptr<zvec::turbo::Quantizer> target_streamer_quantizer_{nullptr};
  IndexQueryMeta original_query_meta_{};

  IndexStreamer::Pointer last_layout_source_;
  struct Source {
    IndexStreamer::Pointer streamer;
    IndexReformer::Pointer reformer;
    std::shared_ptr<turbo::Quantizer> quantizer;
    std::shared_ptr<const std::atomic<bool>> session_active;
  };
  std::vector<Source> sources_;

  IndexBuilder::Pointer target_builder_{nullptr};
  IndexConverter::Pointer target_builder_converter_{nullptr};
  std::shared_ptr<MergedProviderIndexHolder> merged_holder_{};
};

}  // namespace core
}  // namespace zvec
