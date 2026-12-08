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
#include <array>
#include <memory>
#include <zvec/core/framework/index_document.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/turbo/batch_topk.h>
#include "flat_index_format.h"
#include "flat_query_context.h"
#include "flat_searcher.h"
#include "flat_searcher_provider.h"
#include "flat_utility.h"


namespace zvec {
namespace core {

/*! Brute Force Searcher Context
 */
template <size_t BATCH_SIZE>
class FlatSearcherContext : public FlatQueryContext<IndexDocumentHeap> {
 public:
  //! Constructor
  FlatSearcherContext(const FlatSearcher<BATCH_SIZE> *owner)
      : FlatQueryContext<IndexDocumentHeap>(1) {
    this->reset(owner);
  }

  //! Destructor
  ~FlatSearcherContext() override = default;

  //! Set topk of search result
  void set_topk(uint32_t topk) override {
    topk_ = topk;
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

  struct GroupHit {
    node_id_t id{kInvalidNodeId};
    node_id_t vector_id{kInvalidNodeId};
    dist_t score{0.0f};
    uint64_t key{0};

    GroupHit() = default;
    GroupHit(node_id_t doc_id, node_id_t resolved_id, dist_t dist,
             uint64_t primary_key)
        : id(doc_id), vector_id(resolved_id), score(dist), key(primary_key) {}

    bool operator<(const GroupHit &rhs) const {
      return score < rhs.score;
    }
    bool operator>(const GroupHit &rhs) const {
      return score > rhs.score;
    }
  };
  using GroupTopkHeap = ailego::Heap<GroupHit>;

  inline std::map<std::string, GroupTopkHeap> &group_topk_heaps() {
    return group_topk_heaps_;
  }

  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }

  bool fetch_vector() const override {
    return fetch_vector_;
  }

  template <typename Run>
  int run_search(size_t count, const Run &run) try {
    const bool grouped = group_by_search();
    if (grouped && !this->group_by().is_valid()) {
      LOG_ERROR("Invalid group-by function");
      return IndexError_InvalidArgument;
    }

    auto batch = begin_result_batch();
    reset_key_batch();
    prepare_result_rows(count, grouped);
    if (!grouped) {
      for (auto &heap : results_) {
        heap.limit(topk_);
        heap.set_threshold(this->threshold());
      }
    }
    const int status = run();
    return status == 0 ? batch.publish() : status;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int topk_to_group_result(IndexGroupDocumentList &result) {
    auto provider = fetch_vector_ ? owner_->create_flat_provider() : nullptr;
    if (fetch_vector_ && !provider) {
      return IndexError_NoReady;
    }

    std::vector<std::pair<std::string, GroupTopkHeap>> group_topk_list;
    std::vector<std::pair<std::string, float>> best_score_in_groups;
    for (auto itr = group_topk_heaps_.begin(); itr != group_topk_heaps_.end();
         itr++) {
      const std::string &group_id = (*itr).first;
      auto &heap = (*itr).second;
      heap.sort();

      if (heap.size() > 0) {
        float best_score = heap[0].score;
        best_score_in_groups.push_back(std::make_pair(group_id, best_score));
      }
    }

    std::sort(best_score_in_groups.begin(), best_score_in_groups.end(),
              [](const std::pair<std::string, float> &a,
                 const std::pair<std::string, float> &b) -> int {
                return a.second < b.second;
              });

    // truncate to group num
    for (uint32_t i = 0; i < group_num() && i < best_score_in_groups.size();
         ++i) {
      const std::string &group_id = best_score_in_groups[i].first;

      group_topk_list.emplace_back(group_id,
                                   std::move(group_topk_heaps_[group_id]));
    }

    result.resize(group_topk_list.size());

    for (uint32_t i = 0; i < group_topk_list.size(); ++i) {
      const std::string &group_id = group_topk_list[i].first;
      auto &group = result[i];
      group.set_group_id(group_id);
      auto &docs = *group.mutable_docs();
      const auto &hits = group_topk_list[i].second;
      const size_t limit = std::min<size_t>(group_topk_, hits.size());
      const auto end = std::find_if(
          hits.begin(), hits.begin() + limit,
          [this](const auto &hit) { return hit.score > this->threshold(); });
      if (fetch_vector_) docs.reserve(end - hits.begin());
      for (auto hit = hits.begin(); hit != end; ++hit) {
        const node_id_t id = hit->id;
        const float score = hit->score;
        const uint64_t key = hit->key;
        if (fetch_vector_) {
          IndexStorage::MemoryBlock block;
          const int ret = provider->get_vector_by_index(hit->vector_id, block);
          if (ret != 0) return ret;
          docs.emplace_back(key, score, id, std::move(block));
        } else {
          docs.emplace_back(key, score, id);
        }
      }
    }
    return 0;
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
    clear_query_results();
    clear_candidates();
  }

  //! Reset the context
  void reset(const FlatSearcher<BATCH_SIZE> *owner) {
    this->reset();
    reset_key_batch();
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
                ? this->batch_search_row_filter(query, qmeta)
                : this->batch_search_row_nofilter(query, qmeta));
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
                               const IndexQueryMeta &qmeta, uint32_t count);

 protected:
  int score_vector(const FlatSearcherProvider<BATCH_SIZE> &provider,
                   node_id_t id, const void *query, dist_t *dist) const {
    IndexStorage::MemoryBlock feature;
    const int ret = provider.get_vector_by_index(id, feature);
    if (ret != 0) return ret;
    if (quantizer_) {
      *dist = quantizer_->calc_distance_dp_query(feature.data(), query);
    } else {
      owner_->distance_matrix().template distance<1>(
          query, feature.data(), provider.dimension(), dist);
    }
    return 0;
  }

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
                         IndexDocumentHeap *heap) {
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
          block, &batch_queries_[query_index * qmeta.element_size()],
          qmeta.dimension(), scores_);

      for (size_t k = 0; k != K; ++k) {
        IndexDocumentHeap *heap = &results_[query_index++];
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
        block, &batch_queries_[query_index * qmeta.element_size()],
        qmeta.dimension(), scores_);

    IndexDocumentHeap *heap = &results_[query_index];
    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      heap->emplace(0, scores_[i], block_index + i);
    }
  }

  //! Enqueue items into the search heaps (with filter)
  template <size_t K>
  auto batch_enqueue_filter(const void *block, size_t block_index,
                            size_t block_mask, const uint64_t *block_keys,
                            size_t query_index, const IndexQueryMeta &qmeta,
                            size_t query_count) ->
      typename std::enable_if<K != 1 && IsEqualPowerofTwo<K>::value>::type {
    size_t query_batch_count = query_count / K;

    for (size_t i = 0; i != query_batch_count; ++i) {
      owner_->distance_matrix().template distance<BATCH_SIZE, K>(
          block, &batch_queries_[query_index * qmeta.element_size()],
          qmeta.dimension(), scores_);

      for (size_t k = 0; k != K; ++k) {
        IndexDocumentHeap *heap = &results_[query_index++];
        for (size_t j = 0; j != BATCH_SIZE; ++j) {
          if ((block_mask & (1 << j)) != 0) {
            heap->emplace(block_keys[j], scores_[k * BATCH_SIZE + j],
                          block_index + j);
          }
        }
      }  // end of for
    }  // end of for

    size_t query_left_count = query_count % K;
    if (query_left_count != 0) {
      this->batch_enqueue_filter<(K >> 1)>(block, block_index, block_mask,
                                           block_keys, query_index, qmeta,
                                           query_left_count);
    }
  }

  //! Enqueue items into the search heaps (with filter)
  template <size_t K>
  auto batch_enqueue_filter(const void *block, size_t block_index,
                            size_t block_mask, const uint64_t *block_keys,
                            size_t query_index, const IndexQueryMeta &qmeta,
                            size_t query_count) ->
      typename std::enable_if<K == 1>::type {
    ailego_assert(query_count == 1);
    (void)query_count;

    owner_->distance_matrix().template distance<BATCH_SIZE, 1>(
        block, &batch_queries_[query_index * qmeta.element_size()],
        qmeta.dimension(), scores_);

    IndexDocumentHeap *heap = &results_[query_index];
    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      if ((block_mask & (1 << i)) != 0) {
        heap->emplace(block_keys[i], scores_[i], block_index + i);
      }
    }
  }

  //! Enqueue items into the search heaps (without filter)
  template <size_t K>
  auto single_enqueue_nofilter(const void *feature, size_t feature_index,
                               size_t query_index, const IndexQueryMeta &qmeta,
                               size_t query_count, uint64_t feature_key = 0) ->
      typename std::enable_if<K != 1 && IsEqualPowerofTwo<K>::value>::type {
    size_t query_batch_count = query_count / K;

    for (size_t i = 0; i != query_batch_count; ++i) {
      owner_->distance_matrix().template distance<K, 1>(
          &batch_queries_[query_index * qmeta.element_size()], feature,
          qmeta.dimension(), scores_);

      for (size_t k = 0; k != K; ++k) {
        results_[query_index++].emplace(feature_key, scores_[k], feature_index);
      }
    }
    size_t query_left_count = query_count % K;
    if (query_left_count != 0) {
      this->single_enqueue_nofilter<(K >> 1)>(feature, feature_index,
                                              query_index, qmeta,
                                              query_left_count, feature_key);
    }
  }

  //! Enqueue items into the search heaps (without filter)
  template <size_t K>
  auto single_enqueue_nofilter(const void *feature, size_t feature_index,
                               size_t query_index, const IndexQueryMeta &qmeta,
                               size_t query_count, uint64_t feature_key = 0) ->
      typename std::enable_if<K == 1>::type {
    ailego_assert(query_count == 1);
    (void)query_count;

    owner_->distance_matrix().template distance<1>(
        feature, &batch_queries_[query_index * qmeta.element_size()],
        qmeta.dimension(), scores_);
    results_[query_index].emplace(feature_key, scores_[0], feature_index);
  }

 protected:
  // Each storage read owns its rows until the pending batch is consumed.
  // Filtering happens before distance calculation and IDs remain row indices
  // until the final selected rows are mapped to primary keys.
  template <bool Filter>
  int search_row_topk(const void *query, const IndexQueryMeta &qmeta) {
    auto &heap = results_[0];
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
        return IndexError_ReadData;
      }
      const auto *rows = static_cast<const char *>(data.data());
      for (size_t row_offset = 0; row_offset < size;
           row_offset += feature_size_, ++feature_index) {
        if constexpr (Filter) {
          uint64_t key;
          if (const int ret = read_scan_key(feature_index, key); ret != 0)
            return ret;
          if (this->filter()(key)) continue;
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
      documents.emplace_back(0, candidate.score, index);
    }
    return finish_result_keys(1);
  }

  // Share each accepted data batch across all queries before advancing.
  template <bool Filter>
  int batch_search_row_topk(const void *query, const IndexQueryMeta &qmeta,
                            size_t query_count) {
    if (query_count > row_topks_capacity_) {
      row_topks_ = std::make_unique<turbo::BatchTopK[]>(query_count);
      row_topks_capacity_ = query_count;
    }
    auto *topks = row_topks_.get();
    for (size_t q = 0; q < query_count; ++q) {
      auto &heap = results_[q];
      topks[q].reset(heap.limit(), this->threshold());
    }
    const auto *queries = static_cast<const char *>(query);
    const void *batch_queries = query;
    if (row_query_preprocess_) {
      row_query_buffer_.resize(query_count * qmeta.element_size());
      std::memcpy(row_query_buffer_.data(), query, row_query_buffer_.size());
      for (size_t q = 0; q < query_count; ++q) {
        row_query_preprocess_(
            row_query_buffer_.data() + q * qmeta.element_size(),
            qmeta.dimension());
      }
      batch_queries = row_query_buffer_.data();
    }
    size_t feature_index = 0;
    size_t pending = 0;
    auto flush = [&]() {
      if (pending == 0) return;
      for (size_t q = 0; q < query_count; ++q) {
        const size_t query_offset = q * qmeta.element_size();
        if (quantizer_) {
          quantizer_->calc_distance_dp_query_batch(
              row_batch_pointers_.data(), static_cast<int>(pending),
              queries + query_offset, scores_);
        } else {
          row_batch_distance_(
              row_batch_pointers_.data(),
              static_cast<const char *>(batch_queries) + query_offset, pending,
              qmeta.dimension(), scores_,
              row_extra_size_ ? row_batch_extras_.data() : nullptr);
        }
        topks[q].push_block(scores_, row_batch_indices_.data(), pending);
      }
      pending = 0;
    };
    for (size_t offset = 0; offset < features_segment_->data_size();) {
      const size_t size = std::min(size_t{actual_read_size_},
                                   features_segment_->data_size() - offset);
      IndexStorage::MemoryBlock data;
      if (features_segment_->read(offset, data, size) != size || !data.data()) {
        LOG_ERROR("Failed to read data (%zu bytes) from features segment",
                  size);
        return IndexError_ReadData;
      }
      const auto *rows = static_cast<const char *>(data.data());
      for (size_t row_offset = 0; row_offset < size;
           row_offset += feature_size_, ++feature_index) {
        if constexpr (Filter) {
          uint64_t key;
          if (const int ret = read_scan_key(feature_index, key); ret != 0)
            return ret;
          if (this->filter()(key)) continue;
        }
        row_batch_pointers_[pending] = rows + row_offset;
        if (row_extra_size_) {
          row_batch_extras_[pending] =
              rows + row_offset + feature_size_ - row_extra_size_;
        }
        row_batch_indices_[pending] = feature_index;
        if (++pending == BATCH_SIZE) flush();
      }
      // Consume this span for every query while its pointers remain valid.
      flush();
      offset += size;
    }
    for (size_t q = 0; q < query_count; ++q) {
      auto &topk = topks[q];
      topk.finish();
      auto &heap = results_[q];
      auto &documents = heap.mutable_container();
      documents.reserve(topk.size());
      for (size_t i = 0; i < topk.size(); ++i) {
        const auto candidate = topk.result(i);
        const auto index = static_cast<uint32_t>(candidate.id);
        documents.emplace_back(0, candidate.score, index);
      }
    }
    return finish_result_keys(query_count);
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
  int batch_search_row_nofilter(const void *query, const IndexQueryMeta &qmeta);

  //! Similarity search (n rows with filter)
  int batch_search_row_filter(const void *query, const IndexQueryMeta &qmeta);

 private:
  static constexpr size_t kKeyBatchSize = 512;

  void reset_key_batch() noexcept {
    key_batch_begin_ = 0;
    key_batch_end_ = 0;
  }

  int read_scan_key(size_t index, uint64_t &key) {
    if (const char *mapped = owner_->mapped_keys_data()) {
      if (index >= owner_->key_count()) return IndexError_OutOfRange;
      std::memcpy(&key, mapped + index * sizeof(key), sizeof(key));
      return 0;
    }
    if (index < key_batch_begin_ || index >= key_batch_end_) {
      const size_t total = owner_->key_count();
      if (index >= total) return IndexError_OutOfRange;
      const size_t batch = std::min(kKeyBatchSize, total - index);
      const int ret = owner_->read_keys(index, key_batch_.data(), batch);
      if (ret != 0) {
        reset_key_batch();
        return ret;
      }
      key_batch_begin_ = index;
      key_batch_end_ = index + batch;
    }
    key = key_batch_[index - key_batch_begin_];
    return 0;
  }

  int finish_result_keys(size_t query_count) {
    if (query_count == 0) return 0;
    if (const char *mapped = owner_->mapped_keys_data()) {
      const size_t total = owner_->key_count();
      for (size_t q = 0; q < query_count; ++q) {
        auto &heap = results_[q];
        for (auto &doc : heap.mutable_container()) {
          const size_t index = doc.index();
          if (index >= total) return IndexError_OutOfRange;
          uint64_t key;
          std::memcpy(&key, mapped + index * sizeof(key), sizeof(key));
          doc.set_key(key);
        }
        heap.sort();
      }
      return 0;
    }

    // Non-mapped storage (including bypass-only BufferStorage /
    // BufferReadStorage): sort each query's hits in-place by row index so
    // across-query key lookups coalesce into bounded 512-key spans with zero
    // heap allocation.
    constexpr size_t kQueryChunk = 64;
    for (size_t q_base = 0; q_base < query_count; q_base += kQueryChunk) {
      const size_t chunk = std::min(kQueryChunk, query_count - q_base);
      std::array<size_t, kQueryChunk> remaining{};
      for (size_t c = 0; c < chunk; ++c) {
        auto &docs = results_[q_base + c].mutable_container();
        std::sort(docs.begin(), docs.end(),
                  [](const IndexDocument &a, const IndexDocument &b) {
                    return a.index() < b.index();
                  });
        remaining[c] = docs.size();
      }

      while (true) {
        bool any = false;
        size_t window_end = 0;
        for (size_t c = 0; c < chunk; ++c) {
          if (remaining[c] == 0) continue;
          const size_t idx = results_[q_base + c]
                                 .mutable_container()[remaining[c] - 1]
                                 .index();
          if (!any || idx > window_end) {
            window_end = idx;
            any = true;
          }
        }
        if (!any) break;

        size_t window_floor =
            window_end >= kKeyBatchSize ? window_end - kKeyBatchSize + 1 : 0;
        if (key_batch_begin_ < key_batch_end_ &&
            window_end >= key_batch_begin_ && window_end < key_batch_end_) {
          window_floor = std::max(window_floor, key_batch_begin_);
        }

        size_t window_begin = window_end;
        for (size_t c = 0; c < chunk; ++c) {
          const auto &docs = results_[q_base + c].mutable_container();
          size_t pos = remaining[c];
          while (pos > 0 && docs[pos - 1].index() >= window_floor) {
            window_begin =
                std::min<size_t>(window_begin, docs[pos - 1].index());
            --pos;
          }
        }

        if (window_begin < key_batch_begin_ || window_end >= key_batch_end_) {
          const size_t batch = window_end - window_begin + 1;
          const int ret =
              owner_->read_keys(window_begin, key_batch_.data(), batch);
          if (ret != 0) {
            reset_key_batch();
            return ret;
          }
          key_batch_begin_ = window_begin;
          key_batch_end_ = window_end + 1;
        }

        for (size_t c = 0; c < chunk; ++c) {
          auto &docs = results_[q_base + c].mutable_container();
          while (remaining[c] > 0 &&
                 docs[remaining[c] - 1].index() >= window_begin) {
            auto &doc = docs[remaining[c] - 1];
            doc.set_key(key_batch_[doc.index() - key_batch_begin_]);
            --remaining[c];
          }
        }
      }

      for (size_t c = 0; c < chunk; ++c) {
        results_[q_base + c].sort();
      }
    }
    return 0;
  }

  void clear_candidates() override {
    group_topk_heaps_.clear();
  }

  const FlatSearcher<BATCH_SIZE> *owner_{nullptr};
  uint32_t magic_{0};
  uint32_t topk_{0};
  uint32_t feature_size_{0};
  uint32_t actual_read_size_{0};
  IndexStorage::Segment::Pointer features_segment_{};
  std::shared_ptr<zvec::turbo::Quantizer> quantizer_{};
  std::string batch_queries_{};
  turbo::BatchTopK row_topk_;
  IndexMetric::MatrixBatchDistance row_batch_distance_{};
  IndexMetric::DistanceBatchQueryPreprocessFunc row_query_preprocess_{};
  size_t row_extra_size_{0};
  std::vector<uint8_t> row_query_buffer_{};
  std::array<const void *, BATCH_SIZE> row_batch_pointers_{};
  std::array<const void *, BATCH_SIZE> row_batch_extras_{};
  std::array<uint64_t, BATCH_SIZE> row_batch_indices_{};
  float scores_[BATCH_SIZE * BATCH_SIZE];
  bool fetch_vector_{false};

  // group
  uint32_t group_num_{0}, group_topk_{0};
  std::map<std::string, GroupTopkHeap> group_topk_heaps_{};
  std::unique_ptr<turbo::BatchTopK[]> row_topks_;
  size_t row_topks_capacity_{0};
  std::array<uint64_t, kKeyBatchSize> key_batch_{};
  size_t key_batch_begin_{0};
  size_t key_batch_end_{0};
};

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_column_nofilter(
    const void *query, const IndexQueryMeta &qmeta) {
  IndexDocumentHeap *heap = &results_[0];

  size_t left_size = features_segment_->data_size();
  size_t block_size = feature_size_ * BATCH_SIZE;
  size_t read_offset = 0;
  size_t feature_index = 0;
  auto matrix = this->owner_->distance_matrix();

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_; offset += block_size) {
      matrix.template distance<BATCH_SIZE, 1>(
          (const char *)data.data() + offset, query, qmeta.dimension(),
          scores_);

      for (size_t i = 0; i != BATCH_SIZE; ++i) {
        heap->emplace(0, scores_[i], feature_index++);
      }
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  // Process left block features
  size_t left_size_aligned = left_size / block_size * block_size;
  for (size_t offset = 0; offset != left_size_aligned; offset += block_size) {
    matrix.template distance<BATCH_SIZE, 1>((const char *)data.data() + offset,
                                            query, qmeta.dimension(), scores_);

    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      heap->emplace(0, scores_[i], feature_index++);
    }
  }

  // Process left single features
  for (size_t offset = left_size_aligned; offset < left_size;
       offset += feature_size_) {
    float score;
    matrix.template distance<1>((const char *)data.data() + offset, query,
                                qmeta.dimension(), &score);
    heap->emplace(0, score, feature_index++);
  }

  return finish_result_keys(1);
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_column_filter(
    const void *query, const IndexQueryMeta &qmeta) {
  IndexDocumentHeap *heap = &results_[0];

  size_t left_size = features_segment_->data_size();
  size_t block_size = feature_size_ * BATCH_SIZE;
  size_t read_offset = 0;
  size_t feature_index = 0;
  auto matrix = owner_->distance_matrix();

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_; offset += block_size) {
      matrix.template distance<BATCH_SIZE, 1>(
          (const char *)data.data() + offset, query, qmeta.dimension(),
          scores_);

      for (size_t i = 0; i != BATCH_SIZE; ++i) {
        uint64_t feature_key;
        if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
          return ret;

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

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  // Process left block features
  size_t left_size_aligned = left_size / block_size * block_size;
  for (size_t offset = 0; offset != left_size_aligned; offset += block_size) {
    matrix.template distance<BATCH_SIZE, 1>((const char *)data.data() + offset,
                                            query, qmeta.dimension(), scores_);

    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      uint64_t feature_key;
      if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
        return ret;

      if (!this->filter()(feature_key)) {
        heap->emplace(feature_key, scores_[i], feature_index);
      }
      feature_index += 1;
    }
  }

  // Process left single features
  for (size_t offset = left_size_aligned; offset < left_size;
       offset += feature_size_) {
    uint64_t feature_key;
    if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
      return ret;
    if (!this->filter()(feature_key)) {
      float score;
      matrix.template distance<1>((const char *)data.data() + offset, query,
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
  IndexDocumentHeap *heap = &results_[0];

  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    this->enqueue_row_chunk(data.data(), actual_read_size_, query, qmeta,
                            &feature_index, heap);
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  this->enqueue_row_chunk(data.data(), left_size, query, qmeta, &feature_index,
                          heap);
  return finish_result_keys(1);
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_row_filter(
    const void *query, const IndexQueryMeta &qmeta) {
  IndexDocumentHeap *heap = &results_[0];

  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_;
         offset += feature_size_) {
      uint64_t feature_key;
      if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
        return ret;
      if (!this->filter()(feature_key)) {
        float score;
        this->feature_distance((const char *)data.data() + offset, query,
                               qmeta.dimension(), &score);
        heap->emplace(feature_key, score, feature_index);
      }
      feature_index += 1;
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  for (size_t offset = 0; offset < left_size; offset += feature_size_) {
    uint64_t feature_key;
    if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
      return ret;
    if (!this->filter()(feature_key)) {
      float score;
      this->feature_distance((const char *)data.data() + offset, query,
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
  // Transpose queries
  batch_queries_.clear();
  batch_queries_.reserve(query_count * qmeta.element_size());
  TransposeQueries<BATCH_SIZE>(query, qmeta, query_count, &batch_queries_);

  size_t left_size = features_segment_->data_size();
  size_t block_size = feature_size_ * BATCH_SIZE;
  size_t read_offset = 0;
  size_t block_index = 0;

  // Process feature blocks
  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_; offset += block_size) {
      this->batch_enqueue_nofilter<BATCH_SIZE>(
          (const char *)data.data() + offset, block_index, 0, qmeta,
          query_count);
      block_index += BATCH_SIZE;
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  // Process left block features
  size_t left_size_aligned = left_size / block_size * block_size;
  for (size_t offset = 0; offset != left_size_aligned; offset += block_size) {
    this->batch_enqueue_nofilter<BATCH_SIZE>(
        (const char *)data.data() + offset, block_index, 0, qmeta, query_count);
    block_index += BATCH_SIZE;
  }

  // Process left single features
  for (size_t offset = left_size_aligned; offset < left_size;
       offset += feature_size_) {
    this->single_enqueue_nofilter<BATCH_SIZE>(
        (const char *)data.data() + offset, block_index, 0, qmeta, query_count);
    block_index += 1;
  }

  // Normalize results
  return finish_result_keys(results_.size());
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_column_filter(
    const void *query, const IndexQueryMeta &qmeta, size_t query_count) {
  // Transpose queries
  batch_queries_.clear();
  batch_queries_.reserve(query_count * qmeta.element_size());
  TransposeQueries<BATCH_SIZE>(query, qmeta, query_count, &batch_queries_);

  size_t left_size = features_segment_->data_size();
  size_t block_size = feature_size_ * BATCH_SIZE;
  size_t read_offset = 0;
  size_t block_index = 0;

  // Process feature blocks
  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_; offset += block_size) {
      size_t block_mask = 0;
      uint64_t block_keys[BATCH_SIZE];
      for (size_t i = 0; i != BATCH_SIZE; ++i) {
        uint64_t key;
        if (const int ret = read_scan_key(block_index + i, key); ret != 0)
          return ret;
        block_keys[i] = key;
        if (!this->filter()(key)) {
          block_mask |= (1 << i);
        }
      }
      if (block_mask != 0) {
        this->batch_enqueue_filter<BATCH_SIZE>(
            (const char *)data.data() + offset, block_index, block_mask,
            block_keys, 0, qmeta, query_count);
      }
      block_index += BATCH_SIZE;
    }
    read_offset += actual_read_size_;
    left_size -= actual_read_size_;
  }

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  // Process left block features
  size_t left_size_aligned = left_size / block_size * block_size;
  for (size_t offset = 0; offset != left_size_aligned; offset += block_size) {
    size_t block_mask = 0;
    uint64_t block_keys[BATCH_SIZE];
    for (size_t i = 0; i != BATCH_SIZE; ++i) {
      uint64_t key;
      if (const int ret = read_scan_key(block_index + i, key); ret != 0)
        return ret;
      block_keys[i] = key;
      if (!this->filter()(key)) {
        block_mask |= (1 << i);
      }
    }
    if (block_mask != 0) {
      this->batch_enqueue_filter<BATCH_SIZE>((const char *)data.data() + offset,
                                             block_index, block_mask,
                                             block_keys, 0, qmeta, query_count);
    }
    block_index += BATCH_SIZE;
  }

  // Process left single features
  for (size_t offset = left_size_aligned; offset < left_size;
       offset += feature_size_) {
    uint64_t key;
    if (const int ret = read_scan_key(block_index, key); ret != 0) return ret;
    if (!this->filter()(key)) {
      this->single_enqueue_nofilter<BATCH_SIZE>(
          (const char *)data.data() + offset, block_index, 0, qmeta,
          query_count, key);
    }
    block_index += 1;
  }

  // Normalize results
  for (auto &heap : results_) {
    heap.sort();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_row_nofilter(
    const void *query, const IndexQueryMeta &qmeta) {
  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  // Process feature blocks
  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_;
         offset += feature_size_) {
      size_t query_offset = 0;
      const void *feature = (const char *)data.data() + offset;

      for (auto &heap : results_) {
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

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  // Process left features
  for (size_t offset = 0; offset < left_size; offset += feature_size_) {
    size_t query_offset = 0;
    const void *feature = (const char *)data.data() + offset;

    for (auto &heap : results_) {
      float score;
      this->feature_distance(feature, (const char *)query + query_offset,
                             qmeta.dimension(), &score);
      heap.emplace(0, score, feature_index);
      query_offset += qmeta.element_size();
    }
    feature_index += 1;
  }

  // Normalize results
  return finish_result_keys(results_.size());
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::batch_search_row_filter(
    const void *query, const IndexQueryMeta &qmeta) {
  size_t left_size = features_segment_->data_size();
  size_t read_offset = 0;
  size_t feature_index = 0;

  // Process feature blocks
  while (left_size >= actual_read_size_) {
    IndexStorage::MemoryBlock data;
    if (features_segment_->read(read_offset, data, actual_read_size_) !=
        actual_read_size_) {
      LOG_ERROR("Failed to read data (%u bytes) from features segment",
                actual_read_size_);
      return IndexError_ReadData;
    }

    for (size_t offset = 0; offset < actual_read_size_;
         offset += feature_size_) {
      uint64_t feature_key;
      if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
        return ret;

      if (!this->filter()(feature_key)) {
        size_t query_offset = 0;
        const void *feature = (const char *)data.data() + offset;

        for (auto &heap : results_) {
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

  IndexStorage::MemoryBlock data;
  if (features_segment_->read(read_offset, data, left_size) != left_size) {
    LOG_ERROR("Failed to read data (%zu bytes) from features segment",
              left_size);
    return IndexError_ReadData;
  }

  // Process left features
  for (size_t offset = 0; offset < left_size; offset += feature_size_) {
    uint64_t feature_key;
    if (const int ret = read_scan_key(feature_index, feature_key); ret != 0)
      return ret;

    if (!this->filter()(feature_key)) {
      size_t query_offset = 0;
      const void *feature = (const char *)data.data() + offset;

      for (auto &heap : results_) {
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
  for (auto &heap : results_) {
    heap.sort();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::group_by_search_impl(
    const void *query, const IndexQueryMeta &qmeta, uint32_t count) {
  std::function<std::string(uint64_t)> group_by = [&](uint64_t key) {
    return this->group_by()(key);
  };

  auto provider = owner_->create_flat_provider();
  if (!provider) return IndexError_NoReady;

  const size_t total = provider->count();
  if (owner_->has_id_map()) {
    for (size_t q = 0; q < count; ++q) {
      this->group_topk_heaps().clear();

      for (node_id_t id = 0; id < total; ++id) {
        uint64_t key;
        if (const int ret = read_scan_key(id, key); ret != 0) return ret;
        if (!this->filter().is_valid() || !this->filter()(key)) {
          node_id_t target_id = kInvalidNodeId;
          int ret = owner_->lookup_id(key, &target_id);
          if (ret != 0) return ret;
          dist_t dist = 0;
          ret = score_vector(*provider, target_id, query, &dist);
          if (ret != 0) return ret;

          std::string group_id = group_by(key);
          auto &topk_heap = this->group_topk_heaps()[group_id];
          if (topk_heap.empty()) {
            topk_heap.limit_on_demand(this->group_topk());
          }
          topk_heap.emplace(id, target_id, dist, key);
        }
      }
      const int ret = this->topk_to_group_result(group_results_[q]);
      this->group_topk_heaps().clear();
      if (ret != 0) return ret;
      query = static_cast<const char *>(query) + qmeta.element_size();
    }
    return 0;
  }

  if (total > 0 && !owner_->has_mapping()) return IndexError_NoReady;

  bool strictly_monotonic = false;
  if (const int ret =
          owner_->check_keys_strictly_monotonic(&strictly_monotonic);
      ret != 0) {
    return ret;
  }

  // Strictly monotonic keys are mathematically unique, so every physical row
  // resolves to itself without touching mapping_segment_.
  if (strictly_monotonic) {
    for (size_t q = 0; q < count; ++q) {
      this->group_topk_heaps().clear();

      for (node_id_t id = 0; id < total; ++id) {
        uint64_t key;
        if (const int ret = read_scan_key(id, key); ret != 0) return ret;
        if (!this->filter().is_valid() || !this->filter()(key)) {
          dist_t dist = 0;
          const int ret = score_vector(*provider, id, query, &dist);
          if (ret != 0) return ret;

          std::string group_id = group_by(key);
          auto &topk_heap = this->group_topk_heaps()[group_id];
          if (topk_heap.empty()) {
            topk_heap.limit_on_demand(this->group_topk());
          }
          topk_heap.emplace(id, id, dist, key);
        }
      }
      const int ret = this->topk_to_group_result(group_results_[q]);
      this->group_topk_heaps().clear();
      if (ret != 0) return ret;
      query = static_cast<const char *>(query) + qmeta.element_size();
    }
    return 0;
  }

  // Preserve physical row scan order (filter order, vector locality, and
  // tie-breaking) while resolving last-row target_ids in bounded lockstep
  // batches and reusing resolved keys across duplicate rows and queries.
  constexpr size_t kCacheSize = 1024;
  struct ResolvedSlot {
    uint64_t key{0};
    node_id_t target_id{kInvalidNodeId};
    bool valid{false};
  };
  std::array<ResolvedSlot, kCacheSize> resolved_cache{};
  auto cache_slot = [](uint64_t key) -> size_t {
    return static_cast<size_t>((key * 11400714819323198485ULL) >> 54);
  };

  std::array<uint64_t, kKeyBatchSize> batch_keys{};
  std::array<uint16_t, kKeyBatchSize> survivors{};
  std::array<node_id_t, kKeyBatchSize> survivor_targets{};
  std::array<uint64_t, kKeyBatchSize> miss_keys{};
  std::array<node_id_t, kKeyBatchSize> miss_targets{};
  std::array<uint32_t, kKeyBatchSize> lo{};
  std::array<uint32_t, kKeyBatchSize> hi{};
  std::array<uint32_t, kKeyBatchSize> probe_pos{};
  std::array<uint32_t, kKeyBatchSize> probe_row{};
  std::array<uint64_t, kKeyBatchSize> probe_key{};
  std::array<uint16_t, kKeyBatchSize> key_to_probe{};
  std::array<uint32_t, kKeyBatchSize> map_scratch{};
  std::array<uint16_t, kKeyBatchSize> key_order{};

  auto resolve_probes = [&](size_t probe_count) -> int {
    // Coalesce sorted mapping positions within kKeyBatchSize into single
    // read_mappings() calls.
    for (size_t i = 0; i < probe_count;) {
      const size_t p_begin = probe_pos[i];
      size_t j = i + 1;
      while (j < probe_count && probe_pos[j] - p_begin < kKeyBatchSize) {
        ++j;
      }
      const size_t span = probe_pos[j - 1] - p_begin + 1;
      const int ret = owner_->read_mappings(p_begin, map_scratch.data(), span);
      if (ret != 0) return ret;
      for (size_t k = i; k < j; ++k) {
        probe_row[k] = map_scratch[probe_pos[k] - p_begin];
      }
      i = j;
    }

    if (const char *mapped = owner_->mapped_keys_data()) {
      const size_t key_total = owner_->key_count();
      for (size_t i = 0; i < probe_count; ++i) {
        const size_t row_id = probe_row[i];
        if (row_id >= key_total) return IndexError_OutOfRange;
        std::memcpy(&probe_key[i], mapped + row_id * sizeof(uint64_t),
                    sizeof(uint64_t));
      }
      return 0;
    }

    for (size_t i = 0; i < probe_count; ++i) {
      key_order[i] = static_cast<uint16_t>(i);
    }
    std::sort(
        key_order.begin(), key_order.begin() + probe_count,
        [&](uint16_t a, uint16_t b) { return probe_row[a] < probe_row[b]; });
    size_t remaining = probe_count;
    while (remaining > 0) {
      const size_t window_end = probe_row[key_order[remaining - 1]];
      size_t window_floor =
          window_end >= kKeyBatchSize ? window_end - kKeyBatchSize + 1 : 0;
      if (key_batch_begin_ < key_batch_end_ && window_end >= key_batch_begin_ &&
          window_end < key_batch_end_) {
        window_floor = std::max(window_floor, key_batch_begin_);
      }
      size_t first = remaining;
      while (first > 0 && probe_row[key_order[first - 1]] >= window_floor) {
        --first;
      }
      const size_t window_begin = probe_row[key_order[first]];
      if (window_begin < key_batch_begin_ || window_end >= key_batch_end_) {
        const size_t span = window_end - window_begin + 1;
        const int ret =
            owner_->read_keys(window_begin, key_batch_.data(), span);
        if (ret != 0) {
          reset_key_batch();
          return ret;
        }
        key_batch_begin_ = window_begin;
        key_batch_end_ = window_end + 1;
      }
      for (size_t p = first; p < remaining; ++p) {
        const uint16_t slot = key_order[p];
        probe_key[slot] = key_batch_[probe_row[slot] - key_batch_begin_];
      }
      remaining = first;
    }
    return 0;
  };

  auto resolve_miss_batch = [&](size_t unique_misses) -> int {
    std::fill_n(lo.begin(), unique_misses, 0u);
    std::fill_n(hi.begin(), unique_misses, static_cast<uint32_t>(total));

    // Lockstep lower_bound across all sorted unique miss keys.
    while (true) {
      size_t probe_count = 0;
      for (size_t u = 0; u < unique_misses; ++u) {
        if (lo[u] >= hi[u]) continue;
        const uint32_t mid = lo[u] + (hi[u] - lo[u]) / 2;
        if (probe_count == 0 || probe_pos[probe_count - 1] != mid) {
          probe_pos[probe_count++] = mid;
        }
        key_to_probe[u] = static_cast<uint16_t>(probe_count - 1);
      }
      if (probe_count == 0) break;
      const int ret = resolve_probes(probe_count);
      if (ret != 0) return ret;
      for (size_t u = 0; u < unique_misses; ++u) {
        if (lo[u] >= hi[u]) continue;
        const uint16_t slot = key_to_probe[u];
        if (probe_key[slot] < miss_keys[u]) {
          lo[u] = probe_pos[slot] + 1;
        } else {
          hi[u] = probe_pos[slot];
        }
      }
    }

    // Verify lower_bound rows and record initial target_id.
    for (size_t u = 0; u < unique_misses; ++u) {
      if (lo[u] >= total) return IndexError_NoExist;
      probe_pos[u] = lo[u];
    }
    if (const int ret = resolve_probes(unique_misses); ret != 0) return ret;
    size_t dup_check_count = 0;
    for (size_t u = 0; u < unique_misses; ++u) {
      if (probe_key[u] != miss_keys[u]) return IndexError_NoExist;
      miss_targets[u] = probe_row[u];
      if (lo[u] + 1 < total) {
        probe_pos[dup_check_count] = lo[u] + 1;
        key_to_probe[dup_check_count] = static_cast<uint16_t>(u);
        ++dup_check_count;
      }
    }

    // Batch-check lo[u] + 1 to detect duplicate keys; only confirmed duplicates
    // perform upper_bound + batched mapping max scan.
    if (dup_check_count > 0) {
      if (const int ret = resolve_probes(dup_check_count); ret != 0) return ret;
      for (size_t i = 0; i < dup_check_count; ++i) {
        const size_t u = key_to_probe[i];
        if (probe_key[i] == miss_keys[u]) {
          if (probe_row[i] > miss_targets[u]) miss_targets[u] = probe_row[i];
          const int ret = owner_->resolve_duplicate_last_row(
              miss_keys[u], static_cast<size_t>(lo[u]) + 2, &miss_targets[u]);
          if (ret != 0) return ret;
        }
      }
    }
    return 0;
  };

  for (size_t q = 0; q < count; ++q) {
    this->group_topk_heaps().clear();
    node_id_t last_scored_id = kInvalidNodeId;
    dist_t last_scored_dist = 0;

    for (size_t row_begin = 0; row_begin < total; row_begin += kKeyBatchSize) {
      const size_t batch = std::min(kKeyBatchSize, total - row_begin);
      if (row_begin >= key_batch_begin_ &&
          row_begin + batch <= key_batch_end_) {
        std::memcpy(batch_keys.data(),
                    key_batch_.data() + (row_begin - key_batch_begin_),
                    batch * sizeof(uint64_t));
      } else {
        const int ret = owner_->read_keys(row_begin, batch_keys.data(), batch);
        if (ret != 0) return ret;
        std::memcpy(key_batch_.data(), batch_keys.data(),
                    batch * sizeof(uint64_t));
        key_batch_begin_ = row_begin;
        key_batch_end_ = row_begin + batch;
      }

      size_t surv_count = 0;
      size_t miss_count = 0;
      for (size_t i = 0; i < batch; ++i) {
        const uint64_t key = batch_keys[i];
        if (this->filter().is_valid() && this->filter()(key)) continue;
        survivors[surv_count] = static_cast<uint16_t>(i);
        const auto &slot = resolved_cache[cache_slot(key)];
        if (slot.valid && slot.key == key) {
          survivor_targets[surv_count] = slot.target_id;
        } else {
          survivor_targets[surv_count] = kInvalidNodeId;
          miss_keys[miss_count++] = key;
        }
        ++surv_count;
      }

      if (miss_count > 0) {
        std::sort(miss_keys.begin(), miss_keys.begin() + miss_count);
        const size_t unique_misses = static_cast<size_t>(
            std::unique(miss_keys.begin(), miss_keys.begin() + miss_count) -
            miss_keys.begin());
        const int ret = resolve_miss_batch(unique_misses);
        if (ret != 0) return ret;
        for (size_t u = 0; u < unique_misses; ++u) {
          resolved_cache[cache_slot(miss_keys[u])] = {miss_keys[u],
                                                      miss_targets[u], true};
        }
        for (size_t s = 0; s < surv_count; ++s) {
          if (survivor_targets[s] != kInvalidNodeId) continue;
          const uint64_t key = batch_keys[survivors[s]];
          const auto it = std::lower_bound(
              miss_keys.begin(), miss_keys.begin() + unique_misses, key);
          survivor_targets[s] = miss_targets[it - miss_keys.begin()];
        }
      }

      for (size_t s = 0; s < surv_count; ++s) {
        const node_id_t id = static_cast<node_id_t>(row_begin + survivors[s]);
        const uint64_t key = batch_keys[survivors[s]];
        const node_id_t target_id = survivor_targets[s];
        dist_t dist = 0;
        if (target_id == last_scored_id) {
          dist = last_scored_dist;
        } else {
          const int ret = score_vector(*provider, target_id, query, &dist);
          if (ret != 0) return ret;
          last_scored_id = target_id;
          last_scored_dist = dist;
        }

        std::string group_id = group_by(key);
        auto &topk_heap = this->group_topk_heaps()[group_id];
        if (topk_heap.empty()) {
          topk_heap.limit_on_demand(this->group_topk());
        }
        topk_heap.emplace(id, target_id, dist, key);
      }
    }

    const int ret = this->topk_to_group_result(group_results_[q]);
    this->group_topk_heaps().clear();
    if (ret != 0) return ret;
    query = static_cast<const char *>(query) + qmeta.element_size();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcherContext<BATCH_SIZE>::search_bf_by_p_keys_impl(
    const void *query, const std::vector<std::vector<uint64_t>> &p_keys,
    const IndexQueryMeta &qmeta, uint32_t count) {
  if (this->group_by_search()) {
    auto provider = owner_->create_flat_provider();
    if (!provider) return IndexError_NoReady;

    std::function<std::string(uint64_t)> group_by = [&](uint64_t key) {
      return this->group_by()(key);
    };

    for (size_t q = 0; q < count; ++q) {
      this->group_topk_heaps().clear();
      for (size_t idx = 0; idx < p_keys[q].size(); ++idx) {
        uint64_t pk = p_keys[q][idx];
        if (!this->filter().is_valid() || !this->filter()(pk)) {
          node_id_t id = kInvalidNodeId;
          const int lookup_ret = owner_->lookup_id(pk, &id);
          if (lookup_ret == IndexError_NoExist) continue;
          if (lookup_ret != 0) return lookup_ret;
          dist_t dist = 0;
          const int ret = score_vector(*provider, id, query, &dist);
          if (ret != 0) return ret;

          std::string group_id = group_by(pk);
          auto &topk_heap = this->group_topk_heaps()[group_id];
          if (topk_heap.empty()) {
            topk_heap.limit_on_demand(this->group_topk());
          }
          topk_heap.emplace(id, id, dist, pk);
        }
      }
      const int ret = this->topk_to_group_result(group_results_[q]);
      this->group_topk_heaps().clear();
      if (ret != 0) return ret;
      query = static_cast<const char *>(query) + qmeta.element_size();
    }
  } else {
    auto provider = owner_->create_flat_provider();
    if (!provider) return IndexError_NoReady;
    for (size_t q = 0; q < count; ++q) {
      for (size_t idx = 0; idx < p_keys[q].size(); ++idx) {
        uint64_t pk = p_keys[q][idx];
        if (!this->filter().is_valid() || !this->filter()(pk)) {
          node_id_t id = kInvalidNodeId;
          const int lookup_ret = owner_->lookup_id(pk, &id);
          if (lookup_ret == IndexError_NoExist) continue;
          if (lookup_ret != 0) return lookup_ret;
          dist_t dist = 0;
          const int ret = score_vector(*provider, id, query, &dist);
          if (ret != 0) return ret;
          results_[q].emplace(pk, dist, id);
        }
      }
      query = static_cast<const char *>(query) + qmeta.element_size();
    }
    for (auto &heap : results_) {
      heap.sort();
    }
  }
  return 0;
}

}  // namespace core
}  // namespace zvec
