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
#include <zvec/core/framework/index_streamer.h>
#include <zvec/core/interface/vector_source.h>
#include "flat_streamer_entity.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

/*! Flat Streamer
 */
template <size_t BATCH_SIZE>
class FlatStreamer : public IndexStreamer {
 public:
  using ContextPointer = IndexStreamer::Context::UPointer;

  FlatStreamer();
  ~FlatStreamer() override;

  FlatStreamer(const FlatStreamer &streamer) = delete;
  FlatStreamer &operator=(const FlatStreamer &streamer) = delete;

 public:
  //! Initialize Streamer
  int init(const IndexMeta &, const ailego::Params &) override;

  //! Initialize Streamer with a turbo quantizer
  int init(const IndexMeta &, const ailego::Params &,
           const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) override;

  //! Cleanup Streamer
  int cleanup() override;

  //! Create a context
  IndexStreamer::Context::UPointer create_context() const override;

  //! Create a new iterator
  IndexProvider::Pointer create_provider() const override;

  size_t vector_count() const override {
    return state_ == STATE_OPENED ? entity_->vector_count() : 0;
  }

  //! Add a vector into index
  int add_impl(uint64_t pkey, const void *query, const IndexQueryMeta &qmeta,
               Context::UPointer &context) override;

  int add_with_id_impl(uint32_t id, const void *query,
                       const IndexQueryMeta &qmeta,
                       Context::Pointer &context) override;

  //! Similarity search
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  Context::UPointer &context) const override {
    return search_bf_impl(query, qmeta, 1, context);
  }

  //! Similarity search
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  uint32_t count, Context::UPointer &context) const override {
    return search_bf_impl(query, qmeta, count, context);
  }

  //! Similarity brute force search
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     Context::UPointer &context) const override {
    return search_bf_impl(query, qmeta, 1, context);
  }

  //! Similarity brute force search
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     uint32_t count, Context::UPointer &context) const override;

  //! Linear search by primary keys
  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta,
                               Context::UPointer &context) const override {
    return search_bf_by_p_keys_impl(query, p_keys, qmeta, 1, context);
  }

  //! Linear search by primary keys
  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta, uint32_t count,
                               Context::UPointer &context) const override;

  // Candidate-only output for a contiguous reference. Returns NotImplemented
  // without writing output if the request or storage needs full-result search.
  int search_by_p_keys_fast(const void *query,
                            const std::vector<uint64_t> &keys,
                            int64_t *output_ids, float *output_scores,
                            size_t topk, const IndexQueryMeta &qmeta,
                            Context::UPointer &context) const;

  int group_by_search_impl(const void *query, const IndexQueryMeta &qmeta,
                           uint32_t count, Context::UPointer &context) const;

  int group_by_search_p_keys_impl(
      const void *query, const std::vector<std::vector<uint64_t>> &p_keys,
      const IndexQueryMeta &qmeta, uint32_t count,
      Context::Pointer &context) const;

  //! Open index from file path
  int open(IndexStorage::Pointer stg) override;

  int reserve_slots(uint32_t count, bool require_growth = false) override;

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

  const FlatStreamerEntity &entity() const {
    return *entity_;
  }

  bool use_external_vector() const {
    return use_external_vector_;
  }

  //! Retrieve the turbo quantizer
  const std::shared_ptr<zvec::turbo::Quantizer> &quantizer() const {
    return quantizer_;
  }

  const IndexMetric::Pointer &metric() const {
    return metric_;
  }

  const void *get_vector(uint64_t key) const override {
    return this->get_vector_by_key(key);
  }

  int get_vector(const uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return this->get_vector_by_key(key, block);
  }

  const void *get_vector_by_key(uint64_t key) const {
    return entity_->get_vector_by_key(key);
  }

  int get_vector_by_key(const uint64_t key,
                        IndexStorage::MemoryBlock &block) const override {
    return entity_->get_vector_by_key(key, block);
  }
  const void *get_vector_by_id(uint32_t id) const override {
    return entity_->get_vector_by_position(id);
  }

  int get_vector_by_id(const uint32_t id,
                       IndexStorage::MemoryBlock &block) const override {
    return entity_->get_vector_by_position(id, block);
  }

  uint32_t magic() const {
    return magic_;
  }

  //! Retrieve block size of data read
  uint32_t read_block_size() const {
    return read_block_size_;
  }

 private:
  int write_vector(uint64_t key, const void *query, const IndexQueryMeta &qmeta,
                   Context::Pointer &context);

  int search_external(const void *query, const IndexQueryMeta &qmeta,
                      uint32_t count,
                      const std::vector<std::vector<uint64_t>> *keys,
                      Context::Pointer &context) const;

  //! Constants
  static constexpr uint32_t kDefaultBlockVecCount = 32u;
  static constexpr uint32_t kDefaultSegmentSize = 4 * 1024 * 1024u;
  static constexpr float kDefaultDocsSoftLimitRatio = 0.9f;

  enum State { STATE_INIT = 0, STATE_INITED = 1, STATE_OPENED = 2 };

  //! Members
  uint32_t magic_{0};
  uint32_t docs_hard_limit_{std::numeric_limits<uint32_t>::max()};
  uint32_t docs_soft_limit_{0};
  IndexMeta meta_{};
  std::vector<std::vector<std::string>> data_;
  IndexStreamer::Stats stats_{};
  IndexMetric::Pointer metric_{};
  State state_{STATE_INIT};
  mutable std::mutex mapping_mutex_{};
  ailego::SharedMutex dump_mutex_{};
  bool column_major_order_{false};
  bool use_id_map_{true};
  uint32_t read_block_size_{0};
  bool use_contiguous_memory_{false};
  bool use_external_vector_{false};
  std::shared_ptr<zvec::turbo::Quantizer> quantizer_{};
  std::unique_ptr<FlatStreamerEntity> entity_{};
};

}  // namespace core
}  // namespace zvec
