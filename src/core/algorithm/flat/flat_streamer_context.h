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

#include "flat_query_context.h"
#include "flat_streamer.h"

namespace zvec {
namespace core {

/*! Brute Force Streamer Context
 */
template <size_t BATCH_SIZE>
class FlatStreamerContext : public FlatQueryContext<IndexDocumentList> {
 public:
  struct GroupHit {
    key_t key{0};
    node_id_t position{kInvalidNodeId};
    dist_t score{0.0f};

    GroupHit() = default;
    GroupHit(key_t primary_key, node_id_t pos, dist_t dist)
        : key(primary_key), position(pos), score(dist) {}

    bool operator<(const GroupHit &rhs) const {
      return score < rhs.score;
    }
  };
  static_assert(sizeof(GroupHit) == 16, "GroupHit should stay compact");

 private:
  using GroupTopkHeap = ailego::Heap<GroupHit>;

 public:
  //! Constructor
  FlatStreamerContext(const FlatStreamer<BATCH_SIZE> *owner) {
    this->reset(owner);
  }

  //! Destructor
  ~FlatStreamerContext() override = default;

  //! Set topk of search result
  void set_topk(uint32_t topk) override {
    topk_ = topk;
    result_heap_.limit(topk);
  }

  inline IndexDocumentHeap *result_heap() {
    return &result_heap_;
  }

  FlatSearchScratch *search_scratch() {
    return &search_scratch_;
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
  inline std::map<std::string, GroupTopkHeap> &group_topk_heaps() {
    return group_topk_heaps_;
  }
  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }
  bool fetch_vector() const override {
    return fetch_vector_;
  }

  int attach_external_vectors(size_t query_index, const VectorSource &source) {
    // The scan lease has ended. Returned vectors borrow from the source.
    for (auto &doc : results_[query_index]) {
      const void *vector = source.get_vector(doc.key());
      if (!vector) return IndexError_NoExist;
      IndexStorage::MemoryBlock block;
      block.reset(const_cast<void *>(vector));
      doc = IndexDocument(doc.key(), doc.score(), doc.index(), block);
    }
    return 0;
  }

  int topk_to_result(uint32_t idx) try {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    IndexDocumentList docs;
    docs.swap(results_[idx]);
    docs.clear();

    result_heap_.sort();
    const auto &hits = result_heap_.container();
    const size_t limit = std::min<size_t>(topk_, hits.size());
    const auto end = std::find_if(
        hits.begin(), hits.begin() + limit,
        [this](const auto &hit) { return hit.score() > this->threshold(); });
    docs.reserve(end - hits.begin());
    for (auto hit = hits.begin(); hit != end; ++hit) {
      const auto key = hit->key();
      const auto score = hit->score();
      const auto position = hit->index();
      const auto out_index = static_cast<node_id_t>(key);
      if (fetch_vector_ && !owner_->use_external_vector()) {
        IndexStorage::MemoryBlock block;
        const int ret = position != kInvalidNodeId
                            ? owner_->entity().get_vector_for_live_position(
                                  position, key, block)
                            : owner_->entity().get_vector_by_key(key, block);
        if (ret != 0) return ret;
        docs.emplace_back(key, score, out_index, std::move(block));
      } else {
        docs.emplace_back(key, score, out_index);
      }
    }
    results_[idx].swap(docs);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  // Candidate searches consume their heap once. Transfer its document buffer
  // when vectors are not requested; keep the regular materialization path
  // when storage blocks must be pinned for fetch_vector.
  int take_topk_result(uint32_t idx) {
    if (fetch_vector_) return topk_to_result(idx);
    ailego_assert_with(idx < results_.size(), "invalid idx");
    result_heap_.sort();
    auto &documents = result_heap_.mutable_container();
    const size_t limit = std::min(size_t{topk_}, documents.size());
    size_t size = 0;
    for (; size < limit; ++size) {
      if (documents[size].score() > this->threshold()) break;
      *documents[size].mutable_index() =
          static_cast<uint32_t>(documents[size].key());
    }
    documents.resize(size);
    results_[idx].clear();
    results_[idx].swap(documents);
    return 0;
  }

  int topk_to_group_result(size_t query_index) {
    auto &result = group_results_[query_index];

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
        const key_t key = hit->key;
        const node_id_t position = hit->position;
        const auto index = static_cast<node_id_t>(key);
        const float score = hit->score;
        if (fetch_vector_) {
          IndexStorage::MemoryBlock block;
          const int ret = position != kInvalidNodeId
                              ? owner_->entity().get_vector_for_live_position(
                                    position, key, block)
                              : owner_->entity().get_vector_by_key(key, block);
          if (ret != 0) return ret;
          docs.emplace_back(key, score, index, std::move(block));
        } else {
          docs.emplace_back(key, score, index);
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

  void set_vector_source(const VectorSource *source) {
    vector_source_ = source;
  }

  const VectorSource *vector_source() const {
    return vector_source_;
  }

  void reset() override {
    vector_source_ = nullptr;
    clear_query_results();
  }

  //! Reset the context
  void reset(const FlatStreamer<BATCH_SIZE> *owner) {
    const auto *source = vector_source_;
    this->reset();
    vector_source_ = source;
    magic_ = owner->magic();
    owner_ = owner;
    if (owner->quantizer()) {
      this->update_index_quantizer(owner->quantizer());
    } else {
      this->update_index_metric(owner->metric());
    }
  }

  //! Reset all the query results
  void reset_results(size_t qnum) {
    prepare_result_rows(qnum, /*grouped=*/false);
    stats_vec_.resize(qnum);
    for (auto &stats : stats_vec_) {
      stats.clear();
    }
    result_heap_.clear();
    result_heap_.limit(topk_);
    result_heap_.set_threshold(this->threshold());
  }

  Stats *mutable_stats(size_t idx = 0) {
    ailego_assert_with(stats_vec_.size() > idx, "invalid index");
    return &stats_vec_[idx];
  }

 private:
  void clear_candidates() override {
    result_heap_.clear();
    group_topk_heaps_.clear();
  }

  const FlatStreamer<BATCH_SIZE> *owner_{nullptr};
  const VectorSource *vector_source_{nullptr};
  FlatSearchScratch search_scratch_{};
  std::vector<Stats> stats_vec_{};
  uint32_t magic_{0};
  uint32_t topk_{0};
  IndexDocumentHeap result_heap_;
  bool fetch_vector_{false};
  // group
  uint32_t group_num_{0};
  uint32_t group_topk_{0};
  std::map<std::string, GroupTopkHeap> group_topk_heaps_{};
};

}  // namespace core
}  // namespace zvec
