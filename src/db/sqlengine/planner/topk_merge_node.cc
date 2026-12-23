// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "topk_merge_node.h"
#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <new>
#include <arrow/compute/api.h>
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"

namespace zvec::sqlengine {

Result<std::unique_ptr<TopKMergeNode>> TopKMergeNode::Create(
    std::vector<RecallTask> tasks, std::vector<Segment::Ptr> segments,
    QueryInfo::Ptr output, bool descending, ailego::ThreadPool *pool) {
  if (segments.empty()) {
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema: no segments"));
  }
  if (!output || tasks.size() != segments.size()) {
    return tl::make_unexpected(
        Status::InternalError("Invalid topK recall plan"));
  }
  auto table = segments.front()->fetch(
      output->get_selected_scalar_field_names(), std::vector<int>{});
  if (!table.ok()) {
    if (table.status().IsOutOfMemory()) {
      return tl::make_unexpected(
          Status(StatusCode::RESOURCE_EXHAUSTED, table.status().message()));
    }
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema"));
  }
  auto schema =
      Util::append_field(*(*table)->schema(), FIELD_SCORE, arrow::float32());
  schema = FetchVectorOp::append_vector_schema(*output, std::move(schema));
  const auto topn = output->query_topn();
  return std::make_unique<TopKMergeNode>(
      PrivateTag{}, std::move(tasks), std::move(segments), topn, descending,
      pool, std::move(schema), std::move(output));
}

TopKMergeNode::TopKMergeNode(PrivateTag, std::vector<RecallTask> tasks,
                             std::vector<Segment::Ptr> segments, uint32_t topn,
                             bool descending, ailego::ThreadPool *pool,
                             std::shared_ptr<arrow::Schema> schema,
                             QueryInfo::Ptr output)
    : tasks_(std::move(tasks)),
      segments_(std::move(segments)),
      topn_(topn),
      budgeted_(segments_.front()->uses_buffer_storage()),
      candidates_(topn, descending, budgeted_),
      pool_(pool),
      schema_(std::move(schema)),
      output_(std::move(output)) {}

arrow::Status TopKMergeNode::collect(size_t segment, IndexResults &results) {
  auto iter = results.create_iterator();
  if (!iter) return arrow::Status::Invalid("Missing topK result iterator");
  // This cap replaces the per-segment Acero fetch node.
  for (uint64_t ordinal = 0; ordinal < topn_ && iter->valid();
       ++ordinal, iter->next()) {
    const auto row = iter->doc_id();
    if (row > static_cast<idx_t>(std::numeric_limits<int32_t>::max())) {
      return arrow::Status::Invalid("Local row ID overflow");
    }
    candidates_.offer(
        {segment, ordinal, static_cast<int32_t>(row), iter->score()});
  }
  return arrow::Status::OK();
}

arrow::Status TopKMergeNode::prepare() {
  if (topn_ == 0) return arrow::Status::OK();
  // An external caller must use the pool even for a one-segment window.
  // A worker already in this pool runs inline to avoid waiting on itself.
  const bool dispatch = pool_ && pool_->count() && pool_->indexof_this() < 0;
  const size_t window =
      dispatch ? std::min<size_t>(pool_->count(), tasks_.size()) : 1;
  using Slot = Result<IndexResults::Ptr>;
  ailego::ConditionalBudgetedVector<Slot> results(
      window, ailego::ConditionalBudgetedAllocator<Slot>(budgeted_));
  ailego::ConditionalBudgetedVector<std::exception_ptr> exceptions(
      window,
      ailego::ConditionalBudgetedAllocator<std::exception_ptr>(budgeted_));
  for (size_t end = tasks_.size(); end > 0;) {
    const size_t count = std::min(window, end);
    auto recall = [&](size_t i) {
      try {
        results[i] = tasks_[end - 1 - i]();
      } catch (...) {
        exceptions[i] = std::current_exception();
      }
    };
    if (dispatch) {
      auto group = pool_->make_group();
      try {
        for (size_t i = 0; i < count; ++i) group->execute(recall, i);
      } catch (...) {
        // Submitted workers still reference this window's result slots.
        group->wait_finish();
        throw;
      }
      group->wait_finish();
    } else {
      recall(0);
    }
    for (size_t i = 0; i < count; ++i) {
      if (exceptions[i]) std::rethrow_exception(exceptions[i]);
      const size_t segment = end - 1 - i;
      if (!results[i]) {
        if (results[i].error().code() == StatusCode::RESOURCE_EXHAUSTED) {
          return arrow::Status::OutOfMemory(results[i].error().message());
        }
        return arrow::Status::ExecutionError(results[i].error().message());
      }
      if (!*results[i]) return arrow::Status::Invalid("Missing topK results");
      ARROW_RETURN_NOT_OK(collect(segment, **results[i]));
      results[i]->reset();
      tasks_[segment] = nullptr;
    }
    end -= count;
  }
  candidates_.finish();
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> TopKMergeNode::fetch(
    size_t segment, const std::vector<int> &rows,
    std::shared_ptr<arrow::Array> scores) const {
  ARROW_ASSIGN_OR_RAISE(auto batch,
                        segments_[segment]->fetch_record_batch(
                            output_->get_selected_scalar_field_names(), rows));
  ARROW_ASSIGN_OR_RAISE(
      batch,
      batch->AddColumn(batch->num_columns(), FIELD_SCORE, std::move(scores)));
  ARROW_RETURN_NOT_OK(FetchVectorOp::append_vector_columns(
      *segments_[segment], *output_, rows, &batch));
  return batch;
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
TopKMergeNode::materialize() {
  auto *memory_pool = segments_.front()->query_memory_pool();
  constexpr size_t kBatchRows = 1024;
  constexpr size_t kNoGroup = std::numeric_limits<size_t>::max();
  const auto &winners = this->winners();
  const size_t count = std::min(kBatchRows, winners.size() - offset_);

  struct SegmentGroup {
    SegmentGroup(size_t id, bool budgeted)
        : segment(id),
          ranks(ailego::ConditionalBudgetedAllocator<uint32_t>(budgeted)) {}
    size_t segment;
    ailego::ConditionalBudgetedVector<uint32_t> ranks;
  };
  ailego::ConditionalBudgetedVector<size_t> seg_to_group(
      segments_.size(), kNoGroup,
      ailego::ConditionalBudgetedAllocator<size_t>(budgeted_));
  ailego::ConditionalBudgetedVector<SegmentGroup> groups{
      ailego::ConditionalBudgetedAllocator<SegmentGroup>(budgeted_)};
  groups.reserve(std::min(count, segments_.size()));
  bool interleaved = false;
  size_t prev_group = kNoGroup;
  for (uint32_t rank = 0; rank < count; ++rank) {
    const size_t segment = winners[offset_ + rank].segment;
    size_t group_idx = seg_to_group[segment];
    if (group_idx == kNoGroup) {
      group_idx = groups.size();
      seg_to_group[segment] = group_idx;
      groups.emplace_back(segment, budgeted_);
    } else if (group_idx != prev_group) {
      interleaved = true;
    }
    groups[group_idx].ranks.push_back(rank);
    prev_group = group_idx;
  }

  std::array<uint32_t, kBatchRows> take_indices;
  ailego::MemoryReservation batch_memory, row_memory;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  std::vector<int> rows;
  if (budgeted_) {
    ailego::ReserveVectorCapacity(batches, batch_memory, groups.size());
    ailego::ReserveVectorCapacity(rows, row_memory, count);
  } else {
    batches.reserve(groups.size());
    rows.reserve(count);
  }
  uint32_t fetched_position = 0;
  for (const auto &group : groups) {
    rows.clear();
    arrow::FloatBuilder scores(memory_pool);
    ARROW_RETURN_NOT_OK(scores.Reserve(group.ranks.size()));
    for (uint32_t rank : group.ranks) {
      const auto &winner = winners[offset_ + rank];
      rows.push_back(winner.row);
      ARROW_RETURN_NOT_OK(scores.Append(winner.score));
      if (interleaved) take_indices[rank] = fetched_position;
      ++fetched_position;
    }
    ARROW_ASSIGN_OR_RAISE(auto score_array, scores.Finish());
    ARROW_ASSIGN_OR_RAISE(auto batch,
                          fetch(group.segment, rows, std::move(score_array)));
    batches.push_back(std::move(batch));
  }

  ARROW_ASSIGN_OR_RAISE(auto table,
                        arrow::Table::FromRecordBatches(schema_, batches));
  if (!interleaved) {
    ARROW_ASSIGN_OR_RAISE(auto result,
                          table->CombineChunksToBatch(memory_pool));
    offset_ += count;
    return result;
  }
  arrow::UInt32Builder positions(memory_pool);
  ARROW_RETURN_NOT_OK(positions.AppendValues(take_indices.data(), count));
  ARROW_ASSIGN_OR_RAISE(auto indices, positions.Finish());
  arrow::compute::ExecContext context(memory_pool);
  ARROW_ASSIGN_OR_RAISE(
      auto sorted,
      arrow::compute::Take(table, indices,
                           arrow::compute::TakeOptions::Defaults(), &context));
  ARROW_ASSIGN_OR_RAISE(auto result,
                        sorted.table()->CombineChunksToBatch(memory_pool));
  offset_ += count;
  return result;
}

arrow::Status TopKMergeNode::read_next(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  if (!tasks_.empty()) {
    ARROW_RETURN_NOT_OK(prepare());
    tasks_.clear();
  }
  if (offset_ < winners().size()) {
    ARROW_ASSIGN_OR_RAISE(*batch, materialize());
  }
  return arrow::Status::OK();
}

arrow::Status TopKMergeNode::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  batch->reset();
  if (segments_.empty()) return arrow::Status::OK();
  arrow::Status status;
  try {
    status = read_next(batch);
  } catch (const std::bad_alloc &) {
    status = arrow::Status::OutOfMemory("Global topK allocation failed");
  } catch (const std::exception &error) {
    status = arrow::Status::ExecutionError(error.what());
  } catch (...) {
    status = arrow::Status::ExecutionError("Global topK execution failed");
  }
  if (!status.ok() || !*batch) {
    // A failed merge cannot be resumed with a partially consumed window.
    ARROW_RETURN_NOT_OK(Close());
  }
  return status;
}

arrow::Status TopKMergeNode::Close() {
  tasks_.clear();
  segments_.clear();
  candidates_.release();
  output_.reset();
  return arrow::Status::OK();
}

}  // namespace zvec::sqlengine
