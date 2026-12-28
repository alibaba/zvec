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
#include <type_traits>
#include <vector>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_context.h>

namespace zvec {
namespace core {

// Streamers materialize document lists. Searchers expose sorted heap storage.
template <typename Row>
class FlatQueryContext : public IndexContext {
 public:
  const IndexDocumentList &result() const override {
    return result(0);
  }

  const IndexDocumentList &result(size_t index) const override {
    static const IndexDocumentList empty;
    if (results_pending_ || index >= results_.size()) return empty;
    if constexpr (std::is_same_v<Row, IndexDocumentHeap>) {
      return results_[index].container();
    } else {
      return results_[index];
    }
  }

  IndexDocumentList *mutable_result(size_t index) override {
    if (results_pending_ || index >= results_.size()) return nullptr;
    if constexpr (std::is_same_v<Row, IndexDocumentHeap>) {
      return &results_[index].mutable_container();
    } else {
      return &results_[index];
    }
  }

  const IndexGroupDocumentList &group_result() const override {
    return group_result(0);
  }

  const IndexGroupDocumentList &group_result(size_t index) const override {
    static const IndexGroupDocumentList empty;
    return !results_pending_ && index < group_results_.size()
               ? group_results_[index]
               : empty;
  }

  IndexGroupDocumentList *mutable_group_result() override {
    return mutable_group_result(0);
  }

  IndexGroupDocumentList *mutable_group_result(size_t index) override {
    return !results_pending_ && index < group_results_.size()
               ? &group_results_[index]
               : nullptr;
  }

  // Only the buffered IVF parent opts in. Its nprobe controls the size of
  // these heaps independently of the final result count.
  void set_centroid_memory(ailego::MemoryReservation memory) {
    decltype(results_)().swap(results_);
    centroid_memory_.emplace(std::move(memory));
  }

  void clear_query_results() {
    for (auto &row : results_) row.clear();
    for (auto &row : group_results_) row.clear();
  }

  // Filters and external vector sources can inspect this context while scoring.
  // Publish only after every query has finished attaching its result vectors.
  class ResultBatch {
   public:
    explicit ResultBatch(FlatQueryContext &ctx) : ctx_(ctx) {
      ctx_.results_pending_ = true;
    }
    ResultBatch(const ResultBatch &) = delete;
    ResultBatch &operator=(const ResultBatch &) = delete;
    ~ResultBatch() {
      if (!published_) ctx_.clear_query_results();
      ctx_.clear_candidates();
      ctx_.results_pending_ = false;
    }
    int publish() {
      published_ = true;
      return 0;
    }

   private:
    FlatQueryContext &ctx_;
    bool published_{false};
  };

  ResultBatch begin_result_batch() {
    return ResultBatch(*this);
  }

  void prepare_result_rows(size_t count, bool grouped) {
    clear_query_results();
    if (grouped) {
      group_results_.resize(count);
    } else {
      results_.resize(count);
    }
  }

 protected:
  explicit FlatQueryContext(size_t initial_rows = 0) : results_(initial_rows) {}

  std::optional<ailego::MemoryReservation> centroid_memory_;
  std::vector<Row> results_;
  std::vector<IndexGroupDocumentList> group_results_;

 private:
  virtual void clear_candidates() = 0;
  bool results_pending_{false};
};

}  // namespace core
}  // namespace zvec
