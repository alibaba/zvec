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

#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_factory.h>
#include "diskann_algorithm.h"
#include "diskann_builder_entity.h"

namespace zvec {
namespace core {

class DiskAnnBuilder : public IndexBuilder {
 public:
  //! Constructor
  DiskAnnBuilder() = default;

  //! Initialize the builder
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Initialize the builder with an externally constructed data quantizer.
  //! The quantizer must be initialized by the caller; it takes precedence
  //! over the internal factory selection for the full-precision distance
  //! used during graph construction.
  int init(const IndexMeta &meta, const ailego::Params &params,
           const turbo::Quantizer::Pointer &quantizer) override;

  //! Cleanup the builder
  int cleanup() override;

  //! Train the data
  int train(IndexThreads::Pointer threads,
            IndexHolder::Pointer holder) override;

  //! Train the data
  int train(const IndexTrainer::Pointer &trainer) override;

  //! Build the index
  int build(IndexThreads::Pointer threads,
            IndexHolder::Pointer holder) override;

  //! Dump index into storage
  int dump(const IndexDumper::Pointer &dumper) override;

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

  bool buffered_build() const {
    return entity_.buffered_build();
  }

  // A mutable merge source can change before a failed dump is retried.
  // Buffered builds already own the graph's exact input bytes on disk.
  bool retain_merge_graph_input();

  int do_norm(const void *data_ptr, std::string *norm_data);

 private:
  friend struct DiskAnnBuilderTestPeer;
  int train_quantized_data(IndexThreads::Pointer threads);
  int generate_quantized_data(IndexThreads::Pointer threads);

  void encode_pq_batch(const uint8_t *block_data, uint8_t *block_codes,
                       uint64_t begin, uint64_t end);
  int build_internal(IndexThreads::Pointer threads);
  int prune_internal(IndexThreads::Pointer threads);

  // Publish the first failure before logging, which can itself throw.
  bool record_error(int code) noexcept {
    int expected = 0;
    return errcode_.compare_exchange_strong(expected, code);
  }

  void do_build(uint64_t idx, size_t step_size,
                std::atomic<uint64_t> *finished);

  void do_prune(uint64_t idx, size_t step_size,
                std::atomic<uint64_t> *finished);

  int calculate_entry_point();

  int calculate_pq_chunk_num();

  double get_memory_in_bytes(double search_ram_budget) {
    return search_ram_budget * 1024 * 1024 * 1024;
  }

 private:
  enum BuildState {
    BUILD_STATE_INIT = 0,
    BUILD_STATE_INITED = 1,
    BUILD_STATE_TRAINED = 2,
    BUILD_STATE_BUILT = 3
  };

  constexpr static uint32_t kDefaultLogIntervalSecs = 15U;
  constexpr static uint32_t kDefaultListSize = 50U;
  constexpr static uint32_t kDefaultMaxDegree = 100U;
  constexpr static uint32_t kDefaultPqChunkNum = -1U;
  constexpr static uint32_t kDefaultMaxTrainSampleCount = 200000U;
  constexpr static double kDefaultTrainSampleRatio = 1.0;

  std::string data_file_;

  uint32_t max_degree_{kDefaultMaxDegree};
  uint32_t list_size_{kDefaultListSize};
  double memory_limit_{0.0};
  bool memory_limit_set_{false};
  uint32_t max_pq_chunk_num_{kDefaultPqChunkNum};
  uint32_t pq_chunk_num_{kDefaultPqChunkNum};
  bool retain_merge_graph_input_{false};
  uint32_t build_thread_count_{0};
  uint32_t max_train_sample_count_{kDefaultMaxTrainSampleCount};
  double train_sample_ratio_{kDefaultTrainSampleRatio};
  std::string universal_label_{""};
  std::string codebook_prefix_{""};
  std::string index_path_prefix_{"./diskann"};

  BuildState state_{BUILD_STATE_INIT};
  Stats stats_;

  std::atomic<int> errcode_{0};

  IndexMetric::Pointer metric_{};

  std::mutex mutex_{};
  std::condition_variable cond_{};

  IndexMeta raw_meta_;
  IndexMeta build_meta_;

  DiskAnnBuilderEntity entity_{};

  IndexHolder::Pointer holder_;

  DiskAnnAlgorithm::UPointer algo_;
  turbo::Quantizer::Pointer quantizer_;

  //! Externally constructed quantizer for the full-precision distance used
  //! during graph construction, forwarded to every build context's
  //! DistCalculator (may be empty).
  turbo::Quantizer::Pointer data_quantizer_{};

  uint32_t check_interval_secs_{kDefaultLogIntervalSecs};
};

}  // namespace core
}  // namespace zvec
