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
#include <unordered_map>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/container/params.h>
#include <zvec/core/framework/index_searcher.h>
#include "utility/legacy_read_buffer.h"
#include "flat_distance_matrix.h"
#include "flat_index_format.h"

namespace zvec {
namespace core {

template <size_t BATCH_SIZE>
class FlatSearcherContext;
template <size_t BATCH_SIZE>
class FlatSearcherProvider;

/*! Flat Searcher
 */
template <size_t BATCH_SIZE>
class FlatSearcher : public IndexSearcher {
 public:
  //! Destructor
  ~FlatSearcher() override = default;

  //! Initialize Searcher
  int init(const ailego::Params &index_params) override {
    quantizer_.reset();
    params_ = index_params;
    read_block_size_ = FLAT_DEFAULT_READ_BLOCK_SIZE;
    index_params.get(PARAM_FLAT_READ_BLOCK_SIZE, &read_block_size_);
    return 0;
  }

  // The caller supplies vectors/queries in the quantizer's encoded layout.
  // Query conversion remains the responsibility of IndexFlow/the IVF reformer.
  int init(const ailego::Params &params,
           const turbo::Quantizer::Pointer &quantizer) override {
    int ret = init(params);
    if (ret == 0) quantizer_ = quantizer;
    return ret;
  }

  //! Cleanup Searcher
  int cleanup() override {
    return this->unload();
  }

  //! Load index from container
  int load(IndexStorage::Pointer cntr, IndexMetric::Pointer measure) override;

  //! Unload index
  int unload() override {
    magic_ = IndexContext::GenerateMagic();
    distance_matrix_ = {};
    quantizer_.reset();
    container_ = nullptr;
    measure_ = nullptr;
    legacy_quantizer_layout_ = false;
    features_segment_ = nullptr;
    keys_block_.reset();
    keys_segment_.reset();
    key_id_mapping_.reset();
    slot_positions_ = ailego::ConditionalBudgetedVector<uint32_t>{
        ailego::ConditionalBudgetedAllocator<uint32_t>{false}};
    feature_count_ = 0;
    return 0;
  }

  //! Similarity brute force search
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     Context::Pointer &context) const override {
    return this->search_impl(query, qmeta, context);
  }

  //! Similarity brute force search
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     uint32_t count, Context::Pointer &context) const override {
    return this->search_impl(query, qmeta, count, context);
  }

  //! Similarity search
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  Context::Pointer &context) const override;

  //! Similarity search
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  uint32_t count, Context::Pointer &context) const override;

  //! Linear search by primary keys
  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta,
                               Context::Pointer &context) const override {
    return search_bf_by_p_keys_impl(query, p_keys, qmeta, 1, context);
  }

  //! Linear search by primary keys
  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta, uint32_t count,
                               Context::Pointer &context) const override;

  //! Retrieve statistics
  const IndexSearcher::Stats &stats() const override {
    return stats_;
  }

  //! Retrieve meta of index
  const IndexMeta &meta() const override {
    return meta_;
  }

  //! Retrieve params of index
  const ailego::Params &params() const override {
    return params_;
  }

  //! Create a searcher context
  IndexSearcher::Context::Pointer create_context() const override;

  //! Create a searcher provider
  IndexProvider::Pointer create_provider() const override;

  //! Retrieve magic number
  uint32_t magic() const {
    return magic_;
  }

  //! Retrieve block size of data read
  uint32_t read_block_size() const {
    return read_block_size_;
  }

  // Physical slots include gaps. Feature rows are stored compactly in slot
  // order.
  size_t slot_count() const {
    return slot_positions_.empty() ? feature_count_ : slot_positions_.back();
  }

  size_t feature_count() const {
    return feature_count_;
  }

  size_t slot_position(size_t row) const {
    return slot_positions_.empty() ? row : slot_positions_[row];
  }

  bool has_empty_features() const {
    return feature_count_ != stats_.loaded_count();
  }

  // Retrieve index id via primary key, distinguishing missing keys from read
  // errors when resolving on demand through the persisted sorted mapping.
  int lookup_id(key_t key, node_id_t *id) const;

  // Retrieve index id via primary key
  node_id_t get_id(key_t key) const {
    node_id_t id = kInvalidNodeId;
    return lookup_id(key, &id) == 0 ? id : kInvalidNodeId;
  }

  //! Retrieve primary key via index id
  inline bool column_major_order() const {
    return column_major_order_;
  }

  //! Retrieve the distance matrix
  const FlatDistanceMatrix<BATCH_SIZE> &distance_matrix() const {
    return distance_matrix_;
  }

  //! Retrieve the turbo quantizer
  const std::shared_ptr<zvec::turbo::Quantizer> &quantizer() const {
    return quantizer_;
  }

  const IndexMetric::Pointer &metric() const {
    return measure_;
  }

  //! Clone a features segment
  IndexStorage::Segment::Pointer clone_features_segment() const {
    return features_segment_ ? features_segment_->clone() : nullptr;
  }

  const void *get_vector(key_t key) const override {
    if (!container_) return nullptr;
    if (const auto *base = features_segment_->base_data()) {
      const size_t size = meta_.element_size();
      if (!size) return nullptr;
      const size_t count = features_segment_->data_size() / size;
      const auto id = get_id(key);
      if (id >= count) return nullptr;
      if (!column_major_order_ || id >= count - count % BATCH_SIZE)
        return base + id * size;
    }
    // The provider below is temporary, so retain only independent bytes here.
    static thread_local LegacyReadBuffer buffer;
    IndexStorage::MemoryBlock block;
    return get_vector(key, block) == 0
               ? buffer.assign(block, meta_.element_size())
               : nullptr;
  }

  int get_vector(key_t key, IndexStorage::MemoryBlock &block) const override
      try {
    if (!container_) {
      block.reset();
      return IndexError_NoReady;
    }
    auto provider = this->create_flat_provider();
    if (!provider) {
      block.reset();
      return IndexError_NoReady;
    }
    return provider->get_vector(key, block);
  } catch (const std::bad_alloc &) {
    block.reset();
    return IndexError_NoMemory;
  }

 private:
  friend class FlatSearcherContext<BATCH_SIZE>;
  friend class FlatSearcherProvider<BATCH_SIZE>;

  using KeyIdMapAllocator =
      ailego::ConditionalBudgetedAllocator<std::pair<const key_t, node_id_t>>;
  using KeyIdMap = std::unordered_map<key_t, node_id_t, std::hash<key_t>,
                                      std::equal_to<key_t>, KeyIdMapAllocator>;

  bool use_pool_budget() const noexcept {
    return container_ && container_->vec_buffer_pool() != nullptr;
  }

  std::shared_ptr<FlatSearcherProvider<BATCH_SIZE>> create_flat_provider()
      const;

  //! Validate turbo query records, preserving legacy metric assertions.
  int check_query_meta(const IndexQueryMeta &qmeta) const;

  int read_keys(size_t first_index, key_t *keys, size_t count) const;
  size_t key_count() const noexcept {
    return keys_segment_ ? keys_segment_->data_size() / sizeof(key_t) : 0;
  }
  const char *mapped_keys_data() const noexcept {
    return static_cast<const char *>(keys_block_.data());
  }
  bool has_id_map() const noexcept {
    return static_cast<bool>(key_id_mapping_);
  }

  //! Members
  ailego::ConditionalBudgetedVector<uint32_t> slot_positions_{
      ailego::ConditionalBudgetedAllocator<uint32_t>{false}};
  size_t feature_count_{0};
  IndexStorage::Segment::Pointer keys_segment_;
  IndexStorage::MemoryBlock keys_block_{};
  std::shared_ptr<KeyIdMap> key_id_mapping_;
  uint32_t magic_{IndexContext::GenerateMagic()};
  uint32_t read_block_size_{FLAT_DEFAULT_READ_BLOCK_SIZE};
  bool column_major_order_{false};
  bool legacy_quantizer_layout_{false};
  IndexMeta meta_{};
  IndexStorage::Pointer container_{};
  IndexMetric::Pointer measure_{};
  turbo::Quantizer::Pointer quantizer_{};
  ailego::Params params_{};
  IndexStorage::Segment::Pointer features_segment_{};
  FlatDistanceMatrix<BATCH_SIZE> distance_matrix_{};
  IndexSearcher::Stats stats_{};
};

}  // namespace core
}  // namespace zvec
