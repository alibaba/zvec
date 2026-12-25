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

#include "db/sqlengine/planner/invert_recall_node.h"
#include <arrow/api.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/logger/logger.h>
#include "db/sqlengine/planner/invert_search.h"

namespace cp = arrow::compute;

namespace zvec::sqlengine {

arrow::AsyncGenerator<std::optional<cp::ExecBatch>> InvertRecallNode::gen() {
  auto state_ptr = std::make_shared<State>();
  return [self = shared_from_this(), state_ptr = std::move(state_ptr)]()
             -> arrow::Future<std::optional<cp::ExecBatch>> {
    auto &state = *state_ptr;

    if (!state.iter_) {
      auto invert_ret = self->prepare();
      if (!invert_ret) {
        if (invert_ret.error().code() == StatusCode::RESOURCE_EXHAUSTED) {
          return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
              arrow::Status::OutOfMemory(invert_ret.error().message()));
        }
        return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
            arrow::Status::ExecutionError("prepare invert failed:",
                                          invert_ret.error().c_str()));
      }
      state.invert_result_ = invert_ret.value();
      state.iter_ = state.invert_result_->create_iterator();
      state.remaining = state.invert_result_->count();
    }

    if (!state.iter_->valid()) {
      // return nullopt to indicate end
      return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
          std::nullopt);
    }

    // collect a batch
    const size_t capacity =
        std::min<size_t>(self->batch_size_, state.remaining);
    ailego::MemoryReservation indices_memory;
    std::vector<int> indices;
    try {
      if (self->segment_->uses_buffer_storage()) {
        ailego::ReserveVectorCapacity(indices, indices_memory, capacity);
      } else {
        indices.reserve(capacity);
      }
    } catch (const std::bad_alloc &) {
      return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
          arrow::Status::OutOfMemory("Recall row batch exceeds budget"));
    }
    for (; state.iter_->valid() && indices.size() < capacity;
         state.iter_->next(), --state.remaining) {
      if (self->seg_filter_ &&
          self->seg_filter_->is_filtered(state.iter_->doc_id())) {
        continue;
      }
      indices.push_back(state.iter_->doc_id());
    }
    if (indices.empty()) {
      // return nullopt to indicate end
      return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
          std::nullopt);
    }

    auto batch =
        self->segment_->fetch_record_batch(self->fetched_columns_, indices);
    if (!batch.ok()) {
      return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
          batch.status());
    }
    cp::ExecBatch exec_batch(*batch.ValueUnsafe());
    return arrow::Future<std::optional<cp::ExecBatch>>::MakeFinished(
        std::move(exec_batch));
  };
}

Result<InvertedSearchResult::Ptr> InvertRecallNode::prepare() {
  InvertSearch search(segment_.get());
  return search.exec_invert_cond_tree(query_info_->invert_cond().get());
}

}  // namespace zvec::sqlengine
