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

#include <memory>
#include <ailego/parallel/lock.h>
#include "algorithm/hnsw_rabitq/rabitq_reformer.h"
#include "zvec/core/framework/index_framework.h"
#include "zvec/core/framework/index_provider.h"
#include "zvec/core/framework/index_reformer.h"
#include "hnsw_rabitq_algorithm.h"
#include "hnsw_rabitq_query_algorithm.h"
#include "hnsw_rabitq_streamer_entity.h"

namespace zvec {
namespace core {

class HnswRabitqStreamer : public IndexStreamer {
 public:
  using ContextPointer = IndexStreamer::Context::Pointer;

  HnswRabitqStreamer();
  explicit HnswRabitqStreamer(IndexProvider::Pointer provider,
                              RabitqReformer::Pointer reformer = nullptr);
  ~HnswRabitqStreamer() override;

  HnswRabitqStreamer(const HnswRabitqStreamer &streamer) = delete;
  HnswRabitqStreamer &operator=(const HnswRabitqStreamer &streamer) = delete;

  void set_provider(IndexProvider::Pointer provider) {
    provider_ = std::move(provider);
  }

  //! The build-from-original provider binding is not supported: rabitq
  //! already builds from its own provider with rerank semantics, and
  //! accepting this call would silently overwrite it
  int set_provider(IndexProvider::Pointer /*provider*/,
                   const IndexMeta & /*provider_meta*/) override {
    LOG_ERROR("Build from original provider is not supported by rabitq");
    return IndexError_Unsupported;
  }

  void set_reformer(IndexReformer::Pointer reformer) {
    injected_reformer_ = std::dynamic_pointer_cast<RabitqReformer>(reformer);
  }

 protected:
  //! Initialize Streamer
  int init(const IndexMeta &imeta, const ailego::Params &params) override;

  using IndexRunner::train;
  int train(IndexHolder::Pointer holder) override;

  //! Cleanup Streamer
  int cleanup() override;

  //! Create a context
  Context::Pointer create_context() const override;

  //! Create a new iterator
  IndexProvider::Pointer create_provider() const override;

  //! Add a vector into index
  int add_impl(uint64_t pkey, const void *query, const IndexQueryMeta &qmeta,
               Context::Pointer &context) override;

  //! Add a vector with id into index
  int add_with_id_impl(uint32_t id, const void *query,
                       const IndexQueryMeta &qmeta,
                       Context::Pointer &context) override;

  //! Similarity search
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  Context::Pointer &context) const override;

  //! Similarity search
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  uint32_t count, Context::Pointer &context) const override;

  //! Similarity brute force search
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     Context::Pointer &context) const override;

  //! Similarity brute force search
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     uint32_t count, Context::Pointer &context) const override;

  //! Linear search by primary keys
  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta,
                               ContextPointer &context) const override {
    return search_bf_by_p_keys_impl(query, p_keys, qmeta, 1, context);
  }

  //! Linear search by primary keys
  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta, uint32_t count,
                               ContextPointer &context) const override;

  //! Fetch vector by key
  const void *get_vector(uint64_t key) const override {
    return entity_.get_vector_by_key(key);
  }

  int get_vector(const uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return entity_.get_vector_by_key(key, block);
  }

  //! Fetch vector by id
  const void *get_vector_by_id(uint32_t id) const override {
    return entity_.get_vector(id);
  }

  int get_vector_by_id(const uint32_t id,
                       IndexStorage::MemoryBlock &block) const override {
    return entity_.get_vector(id, block);
  }

  //! Open index from file path
  int open(IndexStorage::Pointer stg) override;

  //! Close file
  int close() override;

  //! flush file
  int flush(uint64_t checkpoint) override;

  //! Dump index into storage
  int dump(const IndexDumper::Pointer &dumper) override;

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

  //! Retrieve meta of index
  const IndexMeta &meta() const override {
    return meta_;
  }

  void print_debug_info() override;

 private:
  int persist_model(const IndexStorage::Pointer &storage,
                    RabitqReformer &model);

  inline int check_params(const void *query,
                          const IndexQueryMeta &qmeta) const {
    if (!reformer_) return IndexError_NoReady;
    if (ailego_unlikely(!query)) {
      LOG_ERROR("null query");
      return IndexError_InvalidArgument;
    }
    if (ailego_unlikely(qmeta.dimension() != meta_.dimension() ||
                        qmeta.data_type() != meta_.data_type() ||
                        qmeta.element_size() != meta_.element_size())) {
      LOG_ERROR("Unsupported query meta");
      return IndexError_Mismatch;
    }
    return 0;
  }

  inline int check_sparse_count_is_zero(const uint32_t *sparse_count,
                                        uint32_t count) const {
    for (uint32_t i = 0; i < count; ++i) {
      if (sparse_count[i] != 0)
        LOG_ERROR("Sparse cout is not empty. Index: %u, Sparse Count: %u", i,
                  sparse_count[i]);
      return IndexError_InvalidArgument;
    }

    return 0;
  }

 private:
  //! To share ctx across streamer/searcher, we need to update the context for
  //! current streamer/searcher
  int update_context(HnswRabitqContext *ctx) const;

 private:
  enum State { STATE_INIT = 0, STATE_INITED = 1, STATE_OPENED = 2 };
  class Stats : public IndexStreamer::Stats {
   public:
    void clear() {
      set_revision_id(0u);
      set_loaded_count(0u);
      set_added_count(0u);
      set_discarded_count(0u);
      set_index_size(0u);
      set_dumped_size(0u);
      set_check_point(0u);
      set_create_time(0u);
      set_update_time(0u);
      clear_attributes();
    }
  };

  Stats stats_{};
  HnswRabitqStreamerEntity entity_;
  HnswRabitqAlgorithm::UPointer alg_;
  IndexMeta configured_meta_{};
  IndexMeta meta_{};
  IndexMetric::Pointer metric_{};

  IndexMetric::MatrixDistance add_distance_{};
  IndexMetric::MatrixDistance search_distance_{};

  IndexMetric::MatrixBatchDistance add_batch_distance_{};
  IndexMetric::MatrixBatchDistance search_batch_distance_{};

  // Only an explicitly supplied model belongs to the streamer configuration.
  // Loaded and trained models belong to the current file.
  RabitqReformer::Pointer injected_reformer_;
  RabitqReformer::Pointer reformer_;
  IndexStorage::Pointer training_storage_;
  HnswRabitqQueryAlgorithm::UPointer query_alg_;  // query algorithm
  // provider_ provides raw vector, which is used to build graph
  IndexProvider::Pointer provider_{};
  std::mutex mutex_{};

  size_t max_index_size_{0UL};
  size_t chunk_size_{HnswRabitqEntity::kDefaultChunkSize};
  size_t docs_hard_limit_{HnswRabitqEntity::kDefaultDocsHardLimit};
  size_t docs_soft_limit_{0UL};
  uint32_t min_neighbor_cnt_{0u};
  uint32_t upper_max_neighbor_cnt_{
      HnswRabitqEntity::kDefaultUpperMaxNeighborCnt};
  uint32_t l0_max_neighbor_cnt_{HnswRabitqEntity::kDefaultL0MaxNeighborCnt};
  uint32_t ef_{HnswRabitqEntity::kDefaultEf};
  uint32_t ef_construction_{HnswRabitqEntity::kDefaultEfConstruction};
  uint32_t scaling_factor_{HnswRabitqEntity::kDefaultScalingFactor};
  size_t bruteforce_threshold_{HnswRabitqEntity::kDefaultBruteForceThreshold};
  size_t max_scan_limit_{HnswRabitqEntity::kDefaultMaxScanLimit};
  size_t min_scan_limit_{HnswRabitqEntity::kDefaultMinScanLimit};
  float bf_negative_prob_{HnswRabitqEntity::kDefaultBFNegativeProbability};
  float max_scan_ratio_{HnswRabitqEntity::kDefaultScanRatio};

  uint32_t magic_{0U};
  State state_{STATE_INIT};
  bool bf_enabled_{false};
  bool check_crc_enabled_{false};
  bool filter_same_key_{false};
  bool get_vector_enabled_{false};
  bool force_padding_topk_enabled_{false};
  bool use_id_map_{true};
  bool uses_buffer_pool_{false};

  //! avoid add vector while dumping index
  ailego::SharedMutex shared_mutex_{};
};

}  // namespace core
}  // namespace zvec
