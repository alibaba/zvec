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

#include <array>
#include <cstring>
#include <memory>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_document.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/turbo/batch_topk.h>
#include "utility/group_candidate_collector.h"
#include "utility/group_topk_heap.h"
#include "flat_index_format.h"
#include "flat_searcher.h"
#include "flat_utility.h"


namespace zvec {
namespace core {

/*! Brute Force Searcher Context
 */
template <size_t BATCH_SIZE>
class FlatSearcherContext : public IndexSearcher::Context {
 public:
  //! Constructor
  FlatSearcherContext(const FlatSearcher<BATCH_SIZE> *owner) {
    this->reset(owner);
  }

  //! Destructor
  ~FlatSearcherContext() override = default;

  //! Set topk of search result
  void set_topk(uint32_t topk) override {
    topk_ = topk;
  }

  //! Retrieve search result
  const IndexDocumentList &result() const override {
    return result(0);
  }

  //! Retrieve search result with index
  const IndexDocumentList &result(size_t index) const override {
    return results_.at(index);
  }

  void materialize_results() try {
    const bool reuse = reuse_top_one_buffers(result_heaps_.size());
    results_.resize(result_heaps_.size());
    for (size_t i = 0; i < result_heaps_.size(); ++i) {
      const auto &items = result_heaps_[i].container();
      results_[i].assign(items.begin(), items.end());
      if (reuse && items.capacity() <= 1) {
        result_heaps_[i].clear();
      } else {
        result_heaps_[i].release();
      }
    }
  } catch (const std::bad_alloc &) {
    results_.clear();
    for (auto &heap : result_heaps_) heap.release();
    throw;
  }

  //! Retrieve result object for output
  IndexDocumentList *mutable_result(size_t idx) override {
    return &results_.at(idx);
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result() const override {
    return group_results_[0];
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result(size_t idx) const override {
    return group_results_[idx];
  }

  IndexGroupDocumentList *mutable_group_result() override {
    return &group_results_[0];
  }

  IndexGroupDocumentList *mutable_group_result(size_t idx) override {
    return &group_results_[idx];
  }

  //! Update the parameters of context
  int update(const ailego::Params & /*params*/) override {
    return 0;
  }

  //! Retrieve magic number
  uint32_t magic() const override {
    return magic_;
  }

  //! Get group topk
  inline uint32_t group_topk() const {
    return group_topk_;
  }

  //! Get group num
  inline uint32_t group_num() const {
    return group_num_;
  }

  inline GroupTopkMap<node_id_t, dist_t> &group_topk_heaps() {
    return group_topk_heaps_;
  }

  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }

  bool fetch_vector() const override {
    return fetch_vector_;
  }

  inline void resize_group_results(size_t size) {
    if (group_by_search()) {
      group_results_.resize(size);
    }
  }

  void topk_to_group_result(uint32_t idx) {
    ailego_assert_with(idx < group_results_.size(), "invalid idx");

    group_results_[idx].clear();

    auto group_topk_list = SelectGroupHeaps(group_topk_heaps_, group_num());

    group_results_[idx].resize(group_topk_list.size());
    int provider_status = 0;
    auto provider =
        fetch_vector_ ? owner_->create_provider(provider_status) : nullptr;
    if (fetch_vector_ && !provider)
      throw
          typename FlatSearcher<BATCH_SIZE>::MetadataReadError{provider_status};

    for (uint32_t i = 0; i < group_topk_list.size(); ++i) {
      const std::string &group_id = group_topk_list[i]->first;
      group_results_[idx][i].set_group_id(group_id);

      uint32_t size =
          std::min(group_topk_,
                   static_cast<uint32_t>(group_topk_list[i]->second.size()));

      for (uint32_t j = 0; j < size; ++j) {
        auto score = group_topk_list[i]->second[j].second;
        if (score > this->threshold()) {
          break;
        }

        node_id_t id = group_topk_list[i]->second[j].first;

        const auto key = owner_->key(id);
        if (fetch_vector_) {
          IndexStorage::MemoryBlock block;
          const int ret = provider->get_vector(key, block);
          if (ret != 0)
            throw typename FlatSearcher<BATCH_SIZE>::MetadataReadError{ret};
          group_results_[idx][i].mutable_docs()->emplace_back(key, score, id,
                                                              std::move(block));
        } else {
          group_results_[idx][i].mutable_docs()->emplace_back(key, score, id);
        }
      }
    }
  }

  //! Get if group by search
  bool group_by_search() {
    return group_num_ > 0;
  }

  //! Set group params
  void set_group_params(uint32_t group_num, uint32_t group_topk) override {
    group_num_ = group_num;
    group_topk_ = group_topk;
    group_topk_heaps_.clear();
  }

  void reset() override {
    decltype(results_)().swap(results_);
    for (auto &heap : result_heaps_) heap.release();
    decltype(result_heaps_)().swap(result_heaps_);
    decltype(batch_queries_)().swap(batch_queries_);
    row_topk_.release();
    matrix_scratch_ = {};
    decltype(row_query_buffer_)().swap(row_query_buffer_);
    group_topk_heaps_.clear();
    decltype(group_results_)().swap(group_results_);
  }

  //! Reset the context
  void reset(const FlatSearcher<BATCH_SIZE> *owner) {
    matrix_scratch_ = {};
    magic_ = owner->magic();
    feature_size_ = owner->meta().element_size();

    uint32_t block_size = feature_size_ * BATCH_SIZE;
    actual_read_size_ =
        (owner->read_block_size() + block_size - 1) / block_size * block_size;
    features_segment_ = owner->clone_features_segment();
    quantizer_ = owner->quantizer();
    owner_ = owner;
    row_batch_distance_ = nullptr;
    row_query_preprocess_ = nullptr;
    row_extra_size_ = 0;
    if (!quantizer_ && owner->metric()) {
      row_batch_distance_ = owner->metric()->batch_distance();
      row_query_preprocess_ = owner->metric()->get_query_preprocess_func();
      row_extra_size_ = owner->metric()->extra_values_size_per_vector();
      if (row_extra_size_ >= feature_size_) row_batch_distance_ = nullptr;
    }
    if (quantizer_) {
      this->update_index_quantizer(quantizer_);
    } else {
      this->update_index_metric(owner->metric());
    }
  }

  //! Similarity search
  int search_row(const void *query, const IndexQueryMeta &qmeta) {
    if ((quantizer_ || row_batch_distance_) &&
        topk_ < features_segment_->data_size() / feature_size_) {
      return this->filter().is_valid()
                 ? this->search_row_topk<true>(query, qmeta)
                 : this->search_row_topk<false>(query, qmeta);
    }
    return (this->filter().is_valid()
                ? this->search_row_filter(query, qmeta)
                : this->search_row_nofilter(query, qmeta));
  }

  //! Similarity search
  int search_row(const void *query, const IndexQueryMeta &qmeta, size_t count) {
    if ((quantizer_ || row_batch_distance_) &&
        topk_ < features_segment_->data_size() / feature_size_) {
      if (count == 1) return search_row(query, qmeta);
      return this->filter().is_valid()
                 ? this->batch_search_row_topk<true>(query, qmeta, count)
                 : this->batch_search_row_topk<false>(query, qmeta, count);
    }
    return (this->filter().is_valid()
                ? this->batch_search_row_filter(query, qmeta, count)
                : this->batch_search_row_nofilter(query, qmeta, count));
  }

  //! Similarity search
  int search_column(const void *query, const IndexQueryMeta &qmeta) {
    return (this->filter().is_valid()
                ? this->search_column_filter(query, qmeta)
                : this->search_column_nofilter(query, qmeta));
  }

  //! Similarity search
  int search_column(const void *query, const IndexQueryMeta &qmeta,
                    size_t count) {
    return (this->filter().is_valid()
                ? this->batch_search_column_filter(query, qmeta, count)
                : this->batch_search_column_nofilter(query, qmeta, count));
  }

  int group_by_search_impl(const void *query, const IndexQueryMeta &qmeta,
                           uint32_t count);

  int search_bf_by_p_keys_impl(const void *query,
                               const std::vector<std::vector<uint64_t>> &p_keys,
                               const IndexQueryMeta &qmeta, uint32_t count) {
    if (count == 0 || count != p_keys.size()) return IndexError_InvalidArgument;
    return search_bf_by_key_rows(query, p_keys.data(), qmeta, count);
  }

  int search_bf_by_key_rows(const void *query,
                            const std::vector<uint64_t> *p_keys,
                            const IndexQueryMeta &qmeta, uint32_t count);

 protected:
  //! Compute the distance between a stored feature and a query
  inline void feature_distance(const void *feature, const void *query,
                               size_t dim, float *out) const {
    if (quantizer_) {
      *out = quantizer_->calc_distance_dp_query(feature, query);
    } else {
      owner_->distance_matrix().template distance<1>(feature, query, dim, out);
    }
  }

  //! Compute the quantizer distances of contiguous row features
  inline void quantized_batch_distance(const void *features, size_t num,
                                       const void *query, float *out) const {
    const void *dp_list[BATCH_SIZE];
    for (size_t i = 0; i != num; ++i) {
      dp_list[i] = static_cast<const char *>(features) + i * feature_size_;
    }
    quantizer_->calc_distance_dp_query_batch(dp_list, static_cast<int>(num),
                                             query, out);
  }

  //! Enqueue a chunk of contiguous row features into the heap (no filter)
  void enqueue_row_chunk(const void *data, size_t size, const void *query,
                         const IndexQueryMeta &qmeta, size_t *feature_index,
                         BudgetedIndexCandidateHeap *heap) {
    if (quantizer_) {
      size_t count = size / feature_size_;
      for (size_t i = 0; i < count; i += BATCH_SIZE) {
        size_t num = std::min<size_t>(count - i, BATCH_SIZE);
        this->quantized_batch_distance(
            static_cast<const char *>(data) + i * feature_size_, num, query,
            scores_);
        for (size_t j = 0; j != num; ++j) {
          heap->emplace(0, scores_[j], (*feature_index)++);
        }
      }
    } else {
      auto matrix = owner_->distance_matrix();
      for (size_t offset = 0; offset < size; offset += feature_size_) {
        float score;
        matrix.template distance<1>(static_cast<const char *>(data) + offset,
                                    query, qmeta.dimension(), &score);
        heap->emplace(0, score, (*feature_index)++);
      }
    }
  }

  //! Enqueue items into the search heaps (without filter)
  template <size_t K>
  auto batch_enqueue_nofilter(const void *block, size_t block_index,
                              size_t query_index, const IndexQueryMeta &qmeta,
                              size_t query_count) ->
      typename std::enable_if<K != 1 && IsEqualPowerofTwo<K>::value>::type {
    size_t query_batch_count = query_count / K;

    for (size_t i = 0; i != query_batch_count; ++i) {
      owner_->distance_matrix().template distance<BATCH_SIZE, K>(
          block,
          &batch_queries_[(query_index - query_base_) * qmeta.element_size()],
          qmeta.dimension(), scores_, &matrix_scratch_);

      for (size_t k = 0; k != K; ++k) {
        BudgetedIndexCandidateHeap *heap = &result_heaps_[query_index++];
        for (size_t j = 0; j != BATCH_SIZE; ++j) {
          heap->emplace(0, scores_[k * BATCH_SIZE + j], block_index + j);
        }
      }  // end of for
    }  // end of for

    size_t query_left_count = query_count % K;
    if (query_left_count != 0) {
      this->batch_enqueue_nofilter<(K >> 1)>(block, block_index, query_index,
                                             qmeta, query_left_count);
    }
  }

  //! Enqueue items into the search heaps (without filter)
  template <size_t K>
  auto batch_enqueue_nofilter(const void *block, size_t block_index,
                              size_t query_index, const IndexQueryMeta &qmeta,
                              size_t query_count) ->
      typename std::enable_if<K == 1>::type {
    ailego_assert(query_count == 1);
    (void)query_count;

    owner_->distance_matrix().template distance<BATCH_SIZE, 1>(
        block,
        &batch_queries_[(query_index - query_base_) * qmeta.element_size()],
        qmeta.dimension(), scores_, &matrix_scratch_);

    BudgetedIndexCandidateHeap *heap = &result_heaps_[query_index];
    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      heap->emplace(0, scores_[i], block_index + i);
    }
  }

  //! Enqueue items into the search heaps (with filter)
  template <size_t K>
  auto batch_enqueue_filter(const void *block, size_t block_index,
                            size_t block_mask, size_t query_index,
                            const IndexQueryMeta &qmeta, size_t query_count) ->
      typename std::enable_if<K != 1 && IsEqualPowerofTwo<K>::value>::type {
    size_t query_batch_count = query_count / K;

    for (size_t i = 0; i != query_batch_count; ++i) {
      owner_->distance_matrix().template distance<BATCH_SIZE, K>(
          block,
          &batch_queries_[(query_index - query_base_) * qmeta.element_size()],
          qmeta.dimension(), scores_, &matrix_scratch_);

      for (size_t k = 0; k != K; ++k) {
        BudgetedIndexCandidateHeap *heap = &result_heaps_[query_index++];
        for (size_t j = 0; j != BATCH_SIZE; ++j) {
          if ((block_mask & (1 << j)) != 0) {
            heap->emplace(0, scores_[k * BATCH_SIZE + j], block_index + j);
          }
        }
      }  // end of for
    }  // end of for

    size_t query_left_count = query_count % K;
    if (query_left_count != 0) {
      this->batch_enqueue_filter<(K >> 1)>(
          block, block_index, block_mask, query_index, qmeta, query_left_count);
    }
  }

  //! Enqueue items into the search heaps (with filter)
  template <size_t K>
  auto batch_enqueue_filter(const void *block, size_t block_index,
                            size_t block_mask, size_t query_index,
                            const IndexQueryMeta &qmeta, size_t query_count) ->
      typename std::enable_if<K == 1>::type {
    ailego_assert(query_count == 1);
    (void)query_count;

    owner_->distance_matrix().template distance<BATCH_SIZE, 1>(
        block,
        &batch_queries_[(query_index - query_base_) * qmeta.element_size()],
        qmeta.dimension(), scores_, &matrix_scratch_);

    BudgetedIndexCandidateHeap *heap = &result_heaps_[query_index];
    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      if ((block_mask & (1 << i)) != 0) {
        heap->emplace(0, scores_[i], block_index + i);
      }
    }
  }

  //! Enqueue items into the search heaps (without filter)
  template <size_t K>
  auto single_enqueue_nofilter(const void *feature, size_t feature_index,
                               size_t query_index, const IndexQueryMeta &qmeta,
                               size_t query_count) ->
      typename std::enable_if<K != 1 && IsEqualPowerofTwo<K>::value>::type {
    size_t query_batch_count = query_count / K;

    for (size_t i = 0; i != query_batch_count; ++i) {
      owner_->distance_matrix().template distance<K, 1>(
          &batch_queries_[(query_index - query_base_) * qmeta.element_size()],
          feature, qmeta.dimension(), scores_, &matrix_scratch_);

      for (size_t k = 0; k != K; ++k) {
        result_heaps_[query_index++].emplace(0, scores_[k], feature_index);
      }
    }
    size_t query_left_count = query_count % K;
    if (query_left_count != 0) {
      this->single_enqueue_nofilter<(K >> 1)>(
          feature, feature_index, query_index, qmeta, query_left_count);
    }
  }

  //! Enqueue items into the search heaps (without filter)
  template <size_t K>
  auto single_enqueue_nofilter(const void *feature, size_t feature_index,
                               size_t query_index, const IndexQueryMeta &qmeta,
                               size_t query_count) ->
      typename std::enable_if<K == 1>::type {
    ailego_assert(query_count == 1);
    (void)query_count;

    owner_->distance_matrix().template distance<1>(
        feature,
        &batch_queries_[(query_index - query_base_) * qmeta.element_size()],
        qmeta.dimension(), scores_);
    result_heaps_[query_index].emplace(0, scores_[0], feature_index);
  }

 protected:
  bool reuse_top_one_buffers(size_t count) const {
    // Reuse bounded per-query allocations in the unrestricted column path.
    // With an active budget, release temporary candidates after every search.
    return owner_->column_major_order() && topk_ == 1 && count <= 4096 &&
           ailego::MemoryLimitPool::get_instance().capacity() == 0;
  }

  void prepare_result_heaps(size_t count) {
    // Do not retain a rare batch's array of heap objects after a small query.
    if (result_heaps_.capacity() > 64 && result_heaps_.capacity() / 2 > count)
      decltype(result_heaps_)().swap(result_heaps_);
    result_heaps_.resize(count);
  }

  int batch_search_column(const void *query, const IndexQueryMeta &qmeta,
                          size_t query_count, bool filtered);
  // Each storage read owns its rows until the pending batch is consumed.
  // Filtering happens before distance calculation and IDs remain row indices
  // until the final selected rows are mapped to primary keys.
  template <bool Filter>
  int search_row_topk(const void *query, const IndexQueryMeta &qmeta) {
    results_.clear();
    prepare_result_heaps(1);
    auto &heap = result_heaps_[0];
    heap.clear();
    heap.limit(topk_);
    heap.set_threshold(this->threshold());
    row_topk_.reset(heap.limit(), this->threshold());
    size_t feature_index = 0;
    size_t pending = 0;
    const void *batch_query = query;
    if (row_query_preprocess_) {
      row_query_buffer_.resize(qmeta.element_size());
      std::memcpy(row_query_buffer_.data(), query, qmeta.element_size());
      row_query_preprocess_(row_query_buffer_.data(), qmeta.dimension());
      batch_query = row_query_buffer_.data();
    }
    auto flush = [&]() {
      if (pending == 0) return;
      if (quantizer_) {
        quantizer_->calc_distance_dp_query_batch(row_batch_pointers_.data(),
                                                 static_cast<int>(pending),
                                                 query, scores_);
      } else {
        row_batch_distance_(
            row_batch_pointers_.data(), batch_query, pending, qmeta.dimension(),
            scores_, row_extra_size_ ? row_batch_extras_.data() : nullptr);
      }
      row_topk_.push_block(scores_, row_batch_indices_.data(), pending);
      pending = 0;
    };
    for (size_t offset = 0; offset < features_segment_->data_size();) {
      const size_t size = std::min(size_t{actual_read_size_},
                                   features_segment_->data_size() - offset);
      IndexStorage::MemoryBlock data;
      if (features_segment_->read(offset, data, size) != size || !data.data()) {
        LOG_ERROR("Failed to read data (%zu bytes) from features segment",
                  size);
        return features_segment_->read_error();
      }
      const auto *rows = static_cast<const char *>(data.data());
      for (size_t row_offset = 0; row_offset < size;
           row_offset += feature_size_, ++feature_index) {
        if constexpr (Filter) {
          if (this->filter()(owner_->key(feature_index))) continue;
        }
        row_batch_pointers_[pending] = rows + row_offset;
        if (row_extra_size_) {
          row_batch_extras_[pending] =
              rows + row_offset + feature_size_ - row_extra_size_;
        }
        row_batch_indices_[pending] = feature_index;
        if (++pending == BATCH_SIZE) flush();
      }
      // Do not retain pointers across storage reads or copy vector payloads
      // merely to fill a batch.
      flush();
      offset += size;
    }
    row_topk_.finish();
    auto &documents = heap.mutable_container();
    documents.reserve(row_topk_.size());
    for (size_t i = 0; i < row_topk_.size(); ++i) {
      const auto candidate = row_topk_.result(i);
      const auto index = static_cast<uint32_t>(candidate.id);
      documents.emplace_back(owner_->key(index), candidate.score, index);
    }
    heap.sort();
    return 0;
  }

  // Share each accepted data batch across all queries before advancing.
  template <bool Filter>
  int batch_search_row_topk(const void *query, const IndexQueryMeta &qmeta,
                            size_t query_count) {
    if (!qmeta.element_size() || query_count > SIZE_MAX / qmeta.element_size())
      return IndexError_InvalidArgument;
    results_.clear();
    prepare_result_heaps(query_count);
    for (auto &heap : result_heaps_) {
      heap.clear();
      heap.limit(topk_);
      heap.set_threshold(this->threshold());
    }
    const auto *queries = static_cast<const char *>(query);
    // Keep SIMD selection across reads when the batch fits comfortably.
    // Near the budget, select within one block and merge only its new hits.
    const bool single_block =
        features_segment_->data_size() <= actual_read_size_;
    ailego::BudgetedVector<turbo::BatchTopK> selectors;
    if (!single_block) {
      const auto &pool = ailego::MemoryLimitPool::get_instance();
      const uint64_t capacity = pool.capacity();
      const uint64_t free =
          capacity - std::min<uint64_t>(capacity, pool.used());
      // BatchTopK rounds its two-k workspace to 32 items. Leave room for
      // the feature read and for the final heaps while selectors are live.
      const uint64_t workspace =
          sizeof(turbo::BatchTopK) +
          (2ull * topk_ + 32) * sizeof(turbo::BatchTopK::Candidate);
      if (!capacity ||
          (free > actual_read_size_ &&
           workspace <= (free - actual_read_size_) / query_count / 2)) {
        try {
          decltype(selectors) pending(query_count);
          for (auto &selector : pending)
            selector.reset(result_heaps_.front().limit(), this->threshold());
          selectors.swap(pending);
        } catch (const std::bad_alloc &) {
          // The compact heaps below can still serve this query.
        }
      }
    }
    ailego::BudgetedVector<size_t> accepted_rows;
    for (size_t offset = 0; offset < features_segment_->data_size();) {
      const size_t size = std::min(size_t{actual_read_size_},
                                   features_segment_->data_size() - offset);
      IndexStorage::MemoryBlock data;
      if (features_segment_->read(offset, data, size) != size || !data.data())
        return features_segment_->read_error();
      const auto *rows = static_cast<const char *>(data.data());
      if constexpr (Filter) {
        accepted_rows.clear();
        accepted_rows.reserve(size / feature_size_);
        const size_t first = offset / feature_size_;
        for (size_t i = 0; i < size / feature_size_; ++i)
          if (!this->filter()(owner_->key(first + i)))
            accepted_rows.push_back(i);
      }
      for (size_t q = 0; q < query_count; ++q) {
        auto &heap = result_heaps_[q];
        const size_t row_count =
            Filter ? accepted_rows.size() : size / feature_size_;
        auto &selector = selectors.empty() ? row_topk_ : selectors[q];
        if (selectors.empty()) {
          const float threshold = !heap.empty() && heap.full()
                                      ? heap.front().score()
                                      : this->threshold();
          selector.reset(std::min(heap.limit(), row_count), threshold);
        }
        size_t pending = 0;
        const void *current_query = queries + q * qmeta.element_size();
        if (row_query_preprocess_) {
          row_query_buffer_.resize(qmeta.element_size());
          std::memcpy(row_query_buffer_.data(), current_query,
                      qmeta.element_size());
          row_query_preprocess_(row_query_buffer_.data(), qmeta.dimension());
          current_query = row_query_buffer_.data();
        }
        auto flush = [&] {
          if (!pending) return;
          if (quantizer_) {
            quantizer_->calc_distance_dp_query_batch(row_batch_pointers_.data(),
                                                     static_cast<int>(pending),
                                                     current_query, scores_);
          } else {
            row_batch_distance_(
                row_batch_pointers_.data(), current_query, pending,
                qmeta.dimension(), scores_,
                row_extra_size_ ? row_batch_extras_.data() : nullptr);
          }
          selector.push_block(scores_, row_batch_indices_.data(), pending);
          pending = 0;
        };
        for (size_t i = 0; i < row_count; ++i) {
          const size_t row = Filter ? accepted_rows[i] : i;
          const size_t row_offset = row * feature_size_;
          const size_t feature_index = offset / feature_size_ + row;
          row_batch_pointers_[pending] = rows + row_offset;
          if (row_extra_size_)
            row_batch_extras_[pending] =
                rows + row_offset + feature_size_ - row_extra_size_;
          row_batch_indices_[pending] = feature_index;
          if (++pending == BATCH_SIZE) flush();
        }
        flush();
        if (!selectors.empty() &&
            offset + size < features_segment_->data_size())
          continue;
        selector.finish();
        const bool final_selection = single_block || !selectors.empty();
        if (final_selection) heap.mutable_container().reserve(selector.size());
        for (size_t i = 0; i < selector.size(); ++i) {
          const auto candidate = selector.result(i);
          const auto index = static_cast<uint32_t>(candidate.id);
          if (final_selection) {
            heap.mutable_container().emplace_back(0, candidate.score, index);
          } else {
            heap.emplace(0, candidate.score, index);
          }
        }
      }
      offset += size;
    }
    for (auto &heap : result_heaps_) {
      for (auto &document : heap.mutable_container())
        document.set_key(owner_->key(document.index()));
      heap.sort();
    }
    return 0;
  }

  //! Similarity search (1 column without filter)
  int search_column_nofilter(const void *query, const IndexQueryMeta &qmeta);

  //! Similarity search (1 column with filter)
  int search_column_filter(const void *query, const IndexQueryMeta &qmeta);

  //! Similarity search (1 row without filter)
  int search_row_nofilter(const void *query, const IndexQueryMeta &qmeta);

  //! Similarity search (1 row with filter)
  int search_row_filter(const void *query, const IndexQueryMeta &qmeta);

  //! Similarity search (n columns without filter)
  int batch_search_column_nofilter(const void *query,
                                   const IndexQueryMeta &qmeta,
                                   size_t query_count);

  //! Similarity search (n columns with filter)
  int batch_search_column_filter(const void *query, const IndexQueryMeta &qmeta,
                                 size_t query_count);

  //! Similarity search (n rows without filter)
  int batch_search_row_nofilter(const void *query, const IndexQueryMeta &qmeta,
                                size_t query_count);

  //! Similarity search (n rows with filter)
  int batch_search_row_filter(const void *query, const IndexQueryMeta &qmeta,
                              size_t query_count);

 private:
  // Query-scoped leases must not survive in a worker's pointer-read TLS after
  // the owning centroid index is destroyed. Keep mmap's direct read path.
  size_t read_features(size_t offset, const void **out, size_t bytes,
                       IndexStorage::MemoryBlock &guard) const {
    guard.reset();
    const size_t count = features_segment_->read(offset, guard, bytes);
    *out = guard.data();
    return count;
  }

  const FlatSearcher<BATCH_SIZE> *owner_{nullptr};
  uint32_t magic_{0};
  uint32_t topk_{0};
  uint32_t feature_size_{0};
  uint32_t actual_read_size_{0};
  IndexStorage::Segment::Pointer features_segment_{};
  std::shared_ptr<zvec::turbo::Quantizer> quantizer_{};
  std::vector<BudgetedIndexCandidateHeap,
              ailego::BudgetedAllocator<BudgetedIndexCandidateHeap>>
      result_heaps_{};
  ailego::BudgetedVector<IndexDocumentList> results_;
  std::vector<char, ailego::BudgetedAllocator<char>> batch_queries_{};
  size_t query_base_{0};
  turbo::BatchTopK row_topk_;
  FlatMatrixScratch matrix_scratch_;
  IndexMetric::MatrixBatchDistance row_batch_distance_{};
  IndexMetric::DistanceBatchQueryPreprocessFunc row_query_preprocess_{};
  size_t row_extra_size_{0};
  ailego::BudgetedVector<uint8_t> row_query_buffer_{};
  std::array<const void *, BATCH_SIZE> row_batch_pointers_{};
  std::array<const void *, BATCH_SIZE> row_batch_extras_{};
  std::array<uint64_t, BATCH_SIZE> row_batch_indices_{};
  float scores_[BATCH_SIZE * BATCH_SIZE];
  bool fetch_vector_{false};

  // group
  uint32_t group_num_{0}, group_topk_{0};
  GroupTopkMap<node_id_t, dist_t> group_topk_heaps_{};
  ailego::BudgetedVector<IndexGroupDocumentList> group_results_{};
};

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_column_nofilter(
    const void *query, const IndexQueryMeta &qmeta) {
  prepare_result_heaps(1);
  BudgetedIndexCandidateHeap *heap = &result_heaps_[0];
  results_.clear();
  heap->clear();
  heap->limit(topk_);
  heap->set_threshold(this->threshold());

  size_t left_size = features_segment_->data_size();
  size_t block_size = feature_size_ * BATCH_SIZE;
  size_t read_offset = 0;
  size_t feature_index = 0;
  auto matrix = this->owner_->distance_matrix();

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock read_guard;
    const void *data = nullptr;
    if (read_features(read_offset, &data, actual_read_size_, read_guard) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return features_segment_->read_error();
    }

    for (size_t offset = 0; offset < actual_read_size_; offset += block_size) {
      matrix.template distance<BATCH_SIZE, 1>((const char *)data + offset,
                                              query, qmeta.dimension(), scores_,
                                              &matrix_scratch_);

      for (size_t i = 0; i != BATCH_SIZE; ++i) {
        heap->emplace(0, scores_[i], feature_index++);
      }
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock read_guard;
  const void *data = nullptr;
  if (read_features(read_offset, &data, left_size, read_guard) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return features_segment_->read_error();
  }

  // Process left block features
  size_t left_size_aligned = left_size / block_size * block_size;
  for (size_t offset = 0; offset != left_size_aligned; offset += block_size) {
    matrix.template distance<BATCH_SIZE, 1>((const char *)data + offset, query,
                                            qmeta.dimension(), scores_,
                                            &matrix_scratch_);

    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      heap->emplace(0, scores_[i], feature_index++);
    }
  }

  // Process left single features
  for (size_t offset = left_size_aligned; offset < left_size;
       offset += feature_size_) {
    float score;
    matrix.template distance<1>((const char *)data + offset, query,
                                qmeta.dimension(), &score);
    heap->emplace(0, score, feature_index++);
  }

  for (auto &it : heap->mutable_container()) {
    it.set_key(owner_->key(it.index()));
  }
  heap->sort();
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_column_filter(
    const void *query, const IndexQueryMeta &qmeta) {
  prepare_result_heaps(1);
  BudgetedIndexCandidateHeap *heap = &result_heaps_[0];
  results_.clear();
  heap->clear();
  heap->limit(topk_);
  heap->set_threshold(this->threshold());

  size_t left_size = features_segment_->data_size();
  size_t block_size = feature_size_ * BATCH_SIZE;
  size_t read_offset = 0;
  size_t feature_index = 0;
  auto matrix = owner_->distance_matrix();

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock read_guard;
    const void *data = nullptr;
    if (read_features(read_offset, &data, actual_read_size_, read_guard) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return features_segment_->read_error();
    }

    for (size_t offset = 0; offset < actual_read_size_; offset += block_size) {
      matrix.template distance<BATCH_SIZE, 1>((const char *)data + offset,
                                              query, qmeta.dimension(), scores_,
                                              &matrix_scratch_);

      for (size_t i = 0; i != BATCH_SIZE; ++i) {
        uint64_t feature_key = owner_->key(feature_index);

        if (!this->filter()(feature_key)) {
          if (group_by_search()) {
          }
          heap->emplace(feature_key, scores_[i], feature_index);
        }
        feature_index += 1;
      }
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock read_guard;
  const void *data = nullptr;
  if (read_features(read_offset, &data, left_size, read_guard) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return features_segment_->read_error();
  }

  // Process left block features
  size_t left_size_aligned = left_size / block_size * block_size;
  for (size_t offset = 0; offset != left_size_aligned; offset += block_size) {
    matrix.template distance<BATCH_SIZE, 1>((const char *)data + offset, query,
                                            qmeta.dimension(), scores_,
                                            &matrix_scratch_);

    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      uint64_t feature_key = owner_->key(feature_index);

      if (!this->filter()(feature_key)) {
        heap->emplace(feature_key, scores_[i], feature_index);
      }
      feature_index += 1;
    }
  }

  // Process left single features
  for (size_t offset = left_size_aligned; offset < left_size;
       offset += feature_size_) {
    uint64_t feature_key = owner_->key(feature_index);
    if (!this->filter()(feature_key)) {
      float score;
      matrix.template distance<1>((const char *)data + offset, query,
                                  qmeta.dimension(), &score);
      heap->emplace(feature_key, score, feature_index);
    }
    feature_index += 1;
  }
  heap->sort();
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_row_nofilter(
    const void *query, const IndexQueryMeta &qmeta) {
  prepare_result_heaps(1);
  BudgetedIndexCandidateHeap *heap = &result_heaps_[0];
  results_.clear();
  heap->clear();
  heap->limit(topk_);
  heap->set_threshold(this->threshold());

  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock read_guard;
    const void *data = nullptr;
    if (read_features(read_offset, &data, actual_read_size_, read_guard) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return features_segment_->read_error();
    }

    this->enqueue_row_chunk(data, actual_read_size_, query, qmeta,
                            &feature_index, heap);
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock read_guard;
  const void *data = nullptr;
  if (read_features(read_offset, &data, left_size, read_guard) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return features_segment_->read_error();
  }

  this->enqueue_row_chunk(data, left_size, query, qmeta, &feature_index, heap);
  for (auto &it : heap->mutable_container()) {
    it.set_key(owner_->key(it.index()));
  }
  heap->sort();
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_row_filter(
    const void *query, const IndexQueryMeta &qmeta) {
  prepare_result_heaps(1);
  BudgetedIndexCandidateHeap *heap = &result_heaps_[0];
  results_.clear();
  heap->clear();
  heap->limit(topk_);
  heap->set_threshold(this->threshold());

  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock read_guard;
    const void *data = nullptr;
    if (read_features(read_offset, &data, actual_read_size_, read_guard) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return features_segment_->read_error();
    }

    for (size_t offset = 0; offset < actual_read_size_;
         offset += feature_size_) {
      uint64_t feature_key = owner_->key(feature_index);
      if (!this->filter()(feature_key)) {
        float score;
        this->feature_distance((const char *)data + offset, query,
                               qmeta.dimension(), &score);
        heap->emplace(feature_key, score, feature_index);
      }
      feature_index += 1;
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock read_guard;
  const void *data = nullptr;
  if (read_features(read_offset, &data, left_size, read_guard) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return features_segment_->read_error();
  }

  for (size_t offset = 0; offset < left_size; offset += feature_size_) {
    uint64_t feature_key = owner_->key(feature_index);
    if (!this->filter()(feature_key)) {
      float score;
      this->feature_distance((const char *)data + offset, query,
                             qmeta.dimension(), &score);
      heap->emplace(feature_key, score, feature_index);
    }
    feature_index += 1;
  }
  heap->sort();
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_column_nofilter(
    const void *query, const IndexQueryMeta &qmeta, size_t query_count) {
  return batch_search_column(query, qmeta, query_count, false);
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_column_filter(
    const void *query, const IndexQueryMeta &qmeta, size_t query_count) {
  return batch_search_column(query, qmeta, query_count, true);
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_column(
    const void *query, const IndexQueryMeta &qmeta, size_t query_count,
    bool filtered) {
  if (!qmeta.element_size() || query_count > SIZE_MAX / qmeta.element_size())
    return IndexError_InvalidArgument;
  if (reuse_top_one_buffers(query_count) && results_.size() == query_count) {
    for (auto &result : results_) {
      if (result.capacity() > 1) {
        IndexDocumentList().swap(result);
      } else {
        result.clear();
      }
    }
  } else {
    results_.clear();
  }
  prepare_result_heaps(query_count);
  for (auto &heap : result_heaps_) {
    heap.clear();
    heap.limit(topk_);
    heap.set_threshold(this->threshold());
  }
  auto release_queries = ailego::ScopeGuard::Make([&] {
    decltype(batch_queries_)().swap(batch_queries_);
    query_base_ = 0;
  });
  const size_t query_stride = qmeta.element_size();
  const size_t query_bytes = query_count * query_stride;
  const size_t bounded_tile = std::max<size_t>(
      BATCH_SIZE, (64 * 1024 / query_stride / BATCH_SIZE) * BATCH_SIZE);
  size_t tile_size = std::min(query_count, bounded_tile);
  // For a larger batch retain its transpose if the feature read and result
  // heaps still have headroom. Admission failure falls back to the tiled scan.
  bool first_tile = true;
  auto transpose = [&](size_t base) {
    if (first_tile) {
      first_tile = false;
      if (tile_size < query_count) {
        const auto &pool = ailego::MemoryLimitPool::get_instance();
        const size_t capacity = pool.capacity();
        const size_t free = capacity - std::min(capacity, pool.used());
        if (!capacity || (free > actual_read_size_ &&
                          query_bytes <= (free - actual_read_size_) / 2)) {
          try {
            batch_queries_.reserve(query_bytes);
            tile_size = query_count;
          } catch (const std::bad_alloc &) {
            // The current tile can still fit.
          }
        }
      }
    }
    if (batch_queries_.empty() || query_base_ != base) {
      query_base_ = base;
      batch_queries_.clear();
      TransposeQueries<BATCH_SIZE>(
          static_cast<const char *>(query) + base * query_stride, qmeta,
          std::min(tile_size, query_count - base), &batch_queries_);
    }
  };

  static_assert(BATCH_SIZE <= 32, "A column filter mask holds 32 rows");
  constexpr size_t kMasksPerWindow = 256;
  std::array<uint32_t, kMasksPerWindow> masks;
  alignas(32) std::array<char, 256> selected_row;
  const size_t unit = IndexMeta::AlignSizeof(owner_->meta().data_type());
  const size_t total = features_segment_->data_size();
  for (size_t offset = 0; offset < total;) {
    const size_t bytes = std::min<size_t>(actual_read_size_, total - offset);
    if (!bytes) return IndexError_ReadData;
    IndexStorage::MemoryBlock guard;
    const void *data = nullptr;
    if (read_features(offset, &data, bytes, guard) != bytes)
      return features_segment_->read_error();
    const size_t rows = bytes / feature_size_;
    for (size_t start = 0; start < rows;) {
      const size_t count =
          filtered ? std::min(rows - start, kMasksPerWindow * BATCH_SIZE)
                   : rows;
      const size_t first = offset / feature_size_ + start;
      const char *features =
          static_cast<const char *>(data) + start * feature_size_;
      start += count;
      if (filtered) {
        uint32_t any = 0;
        for (size_t i = 0; i < count; i += BATCH_SIZE) {
          uint32_t mask = 0;
          const size_t n = std::min(BATCH_SIZE, count - i);
          for (size_t j = 0; j < n; ++j)
            if (!this->filter()(owner_->key(first + i + j)))
              mask |= uint32_t{1} << j;
          masks[i / BATCH_SIZE] = mask;
          any |= mask;
        }
        if (!any) continue;
      }
      for (size_t base = 0; base < query_count; base += tile_size) {
        transpose(base);
        const size_t queries = std::min(tile_size, query_count - base);
        size_t i = 0;
        for (; i + BATCH_SIZE <= count; i += BATCH_SIZE) {
          const char *block = features + i * feature_size_;
          if (!filtered) {
            batch_enqueue_nofilter<BATCH_SIZE>(block, first + i, base, qmeta,
                                               queries);
          } else if (const uint32_t mask = masks[i / BATCH_SIZE]) {
            if ((mask & (mask - 1)) == 0 &&
                feature_size_ <= selected_row.size()) {
              // Score just the selected lane using the row-major tail kernel.
              const size_t lane = ailego_ctz32(mask);
              for (size_t j = 0; j < feature_size_ / unit; ++j) {
                std::memcpy(selected_row.data() + j * unit,
                            block + (j * BATCH_SIZE + lane) * unit, unit);
              }
              single_enqueue_nofilter<BATCH_SIZE>(
                  selected_row.data(), first + i + lane, base, qmeta, queries);
            } else {
              batch_enqueue_filter<BATCH_SIZE>(block, first + i, mask, base,
                                               qmeta, queries);
            }
          }
        }
        for (; i < count; ++i) {
          if (!filtered ||
              (masks[i / BATCH_SIZE] & (uint32_t{1} << (i % BATCH_SIZE))))
            single_enqueue_nofilter<BATCH_SIZE>(
                features + i * feature_size_, first + i, base, qmeta, queries);
        }
      }
    }
    offset += bytes;
  }
  for (auto &heap : result_heaps_) {
    for (auto &item : heap.mutable_container())
      item.set_key(owner_->key(item.index()));
    heap.sort();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_row_nofilter(
    const void *query, const IndexQueryMeta &qmeta, size_t query_count) {
  // Initialize resources
  prepare_result_heaps(query_count);
  for (auto &heap : result_heaps_) {
    results_.clear();
    heap.clear();
    heap.limit(topk_);
    heap.set_threshold(this->threshold());
  }

  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  // Process feature blocks
  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock read_guard;
    const void *data = nullptr;
    if (read_features(read_offset, &data, actual_read_size_, read_guard) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return features_segment_->read_error();
    }

    for (size_t offset = 0; offset < actual_read_size_;
         offset += feature_size_) {
      size_t query_offset = 0;
      const void *feature = (const char *)data + offset;

      for (auto &heap : result_heaps_) {
        float score;
        this->feature_distance(feature, (const char *)query + query_offset,
                               qmeta.dimension(), &score);
        heap.emplace(0, score, feature_index);
        query_offset += qmeta.element_size();
      }
      feature_index += 1;
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock read_guard;
  const void *data = nullptr;
  if (read_features(read_offset, &data, left_size, read_guard) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return features_segment_->read_error();
  }

  // Process left features
  for (size_t offset = 0; offset < left_size; offset += feature_size_) {
    size_t query_offset = 0;
    const void *feature = (const char *)data + offset;

    for (auto &heap : result_heaps_) {
      float score;
      this->feature_distance(feature, (const char *)query + query_offset,
                             qmeta.dimension(), &score);
      heap.emplace(0, score, feature_index);
      query_offset += qmeta.element_size();
    }
    feature_index += 1;
  }

  // Normalize results
  for (auto &heap : result_heaps_) {
    for (auto &it : heap.mutable_container()) {
      it.set_key(owner_->key(it.index()));
    }
    heap.sort();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_row_filter(
    const void *query, const IndexQueryMeta &qmeta, size_t query_count) {
  // Initialize resources
  prepare_result_heaps(query_count);
  for (auto &heap : result_heaps_) {
    results_.clear();
    heap.clear();
    heap.limit(topk_);
    heap.set_threshold(this->threshold());
  }

  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  // Process feature blocks
  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock read_guard;
    const void *data = nullptr;
    if (read_features(read_offset, &data, actual_read_size_, read_guard) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return features_segment_->read_error();
    }

    for (size_t offset = 0; offset < actual_read_size_;
         offset += feature_size_) {
      uint64_t feature_key = owner_->key(feature_index);

      if (!this->filter()(feature_key)) {
        size_t query_offset = 0;
        const void *feature = (const char *)data + offset;

        for (auto &heap : result_heaps_) {
          float score;
          this->feature_distance(feature, (const char *)query + query_offset,
                                 qmeta.dimension(), &score);
          heap.emplace(feature_key, score, feature_index);
          query_offset += qmeta.element_size();
        }
      }
      feature_index += 1;
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock read_guard;
  const void *data = nullptr;
  if (read_features(read_offset, &data, left_size, read_guard) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return features_segment_->read_error();
  }

  // Process left features
  for (size_t offset = 0; offset < left_size; offset += feature_size_) {
    uint64_t feature_key = owner_->key(feature_index);

    if (!this->filter()(feature_key)) {
      size_t query_offset = 0;
      const void *feature = (const char *)data + offset;

      for (auto &heap : result_heaps_) {
        float score;
        this->feature_distance(feature, (const char *)query + query_offset,
                               qmeta.dimension(), &score);
        heap.emplace(feature_key, score, feature_index);
        query_offset += qmeta.element_size();
      }
    }
    feature_index += 1;
  }

  // Normalize results
  for (auto &heap : result_heaps_) {
    heap.sort();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::group_by_search_impl(
    const void *query, const IndexQueryMeta &qmeta, uint32_t count) {
  this->resize_group_results(count);
  if (!this->group_by().is_valid()) {
    LOG_ERROR("Invalid group-by function");
    return IndexError_InvalidArgument;
  }

  std::function<std::string(uint64_t)> group_by = [&](uint64_t key) {
    return this->group_by()(key);
  };

  int provider_status = 0;
  auto provider = owner_->create_provider(provider_status);
  if (!provider) return provider_status;

  for (size_t q = 0; q < count; ++q) {
    this->group_topk_heaps().clear();
    GroupCandidateCollector groups(this->group_num(), this->group_topk());

    for (node_id_t id = 0; id < provider->count(); ++id) {
      if (!this->filter().is_valid() || !this->filter()(owner_->key(id))) {
        IndexStorage::MemoryBlock vector_block;
        const int read_status =
            provider->get_vector(owner_->key(id), vector_block);
        if (read_status != 0) return read_status;
        const void *vector = vector_block.data();
        dist_t dist = 0;
        if (quantizer_) {
          dist = quantizer_->calc_distance_dp_query(vector, query);
        } else {
          owner_->distance_matrix().template distance<1>(
              query, vector, provider->dimension(), &dist);
        }

        std::string group_id = group_by(owner_->key(id));
        int ret = groups.add(group_id, id, dist);
        if (ret != 0) return ret;
      }
    }
    int ret = groups.finish_heaps(this->group_topk_heaps(), this->group_topk());
    if (ret != 0) return ret;
    this->topk_to_group_result(q);
    query = static_cast<const char *>(query) + qmeta.element_size();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_bf_by_key_rows(
    const void *query, const std::vector<uint64_t> *p_keys,
    const IndexQueryMeta &qmeta, uint32_t count) {
  int provider_status = 0;
  auto provider = owner_->create_provider(provider_status);
  if (!provider) return provider_status;
  if (this->group_by_search()) {
    this->resize_group_results(count);
    if (!this->group_by().is_valid()) {
      LOG_ERROR("Invalid group-by function");
      return IndexError_InvalidArgument;
    }

    std::function<std::string(uint64_t)> group_by = [&](uint64_t key) {
      return this->group_by()(key);
    };

    for (size_t q = 0; q < count; ++q) {
      this->group_topk_heaps().clear();
      GroupCandidateCollector groups(this->group_num(), this->group_topk());
      for (size_t idx = 0; idx < p_keys[q].size(); ++idx) {
        uint64_t pk = p_keys[q][idx];
        if (!this->filter().is_valid() || !this->filter()(pk)) {
          IndexStorage::MemoryBlock vector_block;
          const int read_status = provider->get_vector(pk, vector_block);
          if (read_status != 0) return read_status;
          const void *vector = vector_block.data();
          dist_t dist = 0;
          if (quantizer_) {
            dist = quantizer_->calc_distance_dp_query(vector, query);
          } else {
            owner_->distance_matrix().template distance<1>(
                query, vector, provider->dimension(), &dist);
          }

          std::string group_id = group_by(pk);
          int ret = groups.add(group_id, owner_->get_id(pk), dist);
          if (ret != 0) return ret;
        }
      }
      int ret =
          groups.finish_heaps(this->group_topk_heaps(), this->group_topk());
      if (ret != 0) return ret;
      this->topk_to_group_result(q);
      query = static_cast<const char *>(query) + qmeta.element_size();
    }
  } else {
    prepare_result_heaps(count);
    for (auto &heap : result_heaps_) {
      results_.clear();
      heap.clear();
      heap.limit(topk_);
      heap.set_threshold(this->threshold());
    }
    for (size_t q = 0; q < count; ++q) {
      for (size_t idx = 0; idx < p_keys[q].size(); ++idx) {
        uint64_t pk = p_keys[q][idx];
        if (!this->filter().is_valid() || !this->filter()(pk)) {
          IndexStorage::MemoryBlock vector_block;
          const int read_status = provider->get_vector(pk, vector_block);
          if (read_status != 0) return read_status;
          const void *vector = vector_block.data();
          dist_t dist = 0;
          if (quantizer_) {
            dist = quantizer_->calc_distance_dp_query(vector, query);
          } else {
            owner_->distance_matrix().template distance<1>(
                query, vector, provider->dimension(), &dist);
          }
          result_heaps_[q].emplace(pk, dist, owner_->get_id(pk));
        }
      }
      query = static_cast<const char *>(query) + qmeta.element_size();
    }
    for (auto &heap : result_heaps_) {
      heap.sort();
    }
  }
  return 0;
}

}  // namespace core
}  // namespace zvec
