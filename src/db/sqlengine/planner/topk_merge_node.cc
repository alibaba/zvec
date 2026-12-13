// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "topk_merge_node.h"
#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <new>
#include <string_view>
#include <unordered_set>
#include <arrow/compute/api.h>
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"

namespace zvec::sqlengine {
namespace {

std::vector<std::string> DeduplicateFieldNames(
    const std::vector<std::string> &names) {
  std::vector<std::string> unique;
  unique.reserve(names.size());
  std::unordered_set<std::string_view> seen;
  seen.reserve(names.size());
  for (const auto &name : names) {
    if (seen.insert(name).second) {
      unique.push_back(name);
    }
  }
  return unique;
}

std::vector<FieldAndSchema> DeduplicateVectorFields(
    const std::vector<FieldAndSchema> &fields) {
  std::vector<FieldAndSchema> unique;
  unique.reserve(fields.size());
  std::unordered_set<std::string_view> seen;
  seen.reserve(fields.size());
  for (const auto &field : fields) {
    if (seen.insert(field.field_name).second) {
      unique.push_back(field);
    }
  }
  return unique;
}

}  // namespace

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
  auto scalar_fields =
      DeduplicateFieldNames(output->get_selected_scalar_field_names());
  auto table = segments.front()->fetch(scalar_fields, std::vector<int>{});
  if (!table) {
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema"));
  }
  auto schema =
      Util::append_field(*table->schema(), FIELD_SCORE, arrow::float32());
  std::vector<FieldAndSchema> vector_fields;
  if (!output->fts_cond_info() && output->is_include_vector()) {
    vector_fields = DeduplicateVectorFields(output->selected_vector_fields());
    for (const auto &field : vector_fields) {
      if (field.field_schema_ptr->is_dense_vector()) {
        schema = Util::append_field(*schema, field.field_name, arrow::binary());
      } else {
        schema =
            Util::append_field(*schema, field.field_name, Util::sparse_type());
      }
    }
  }
  return std::make_unique<TopKMergeNode>(
      PrivateTag{}, std::move(tasks), std::move(segments), output->query_topn(),
      descending, pool, std::move(schema), std::move(scalar_fields),
      std::move(vector_fields));
}

TopKMergeNode::TopKMergeNode(PrivateTag, std::vector<RecallTask> tasks,
                             std::vector<Segment::Ptr> segments, uint32_t topn,
                             bool descending, ailego::ThreadPool *pool,
                             std::shared_ptr<arrow::Schema> schema,
                             std::vector<std::string> scalar_fields,
                             std::vector<FieldAndSchema> vector_fields)
    : tasks_(std::move(tasks)),
      segments_(std::move(segments)),
      topn_(topn),
      candidates_(topn, descending),
      pool_(pool),
      schema_(std::move(schema)),
      scalar_fields_(std::move(scalar_fields)),
      vector_fields_(std::move(vector_fields)) {}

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
  std::vector<Result<IndexResults::Ptr>> results(window);
  std::vector<std::exception_ptr> exceptions(window);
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
  auto table = segments_[segment]->fetch(scalar_fields_, rows);
  if (!table) return arrow::Status::ExecutionError("Cannot fetch topK winners");
  ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch());
  ARROW_ASSIGN_OR_RAISE(
      batch,
      batch->AddColumn(batch->num_columns(), FIELD_SCORE, std::move(scores)));
  for (const auto &field : vector_fields_) {
    Result<std::shared_ptr<arrow::Array>> array_res;
    if (field.field_schema_ptr->is_dense_vector()) {
      array_res = FetchVectorOp::fetch_dense_vector(*segments_[segment],
                                                    field.field_name, rows);
    } else {
      array_res = FetchVectorOp::fetch_sparse_vector(*segments_[segment],
                                                     field.field_name, rows);
    }
    if (!array_res) {
      return arrow::Status::ExecutionError("fetch vector failed:",
                                           array_res.error().c_str());
    }
    ARROW_ASSIGN_OR_RAISE(
        batch, batch->AddColumn(batch->num_columns(), field.field_name,
                                std::move(array_res.value())));
  }
  return batch;
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
TopKMergeNode::materialize() {
  auto *memory_pool = arrow::default_memory_pool();
  constexpr size_t kBatchRows = 1024;
  constexpr size_t kNoGroup = std::numeric_limits<size_t>::max();
  const auto &winners = this->winners();
  const size_t count = std::min(kBatchRows, winners.size() - offset_);

  struct SegmentGroup {
    size_t segment;
    std::vector<uint32_t> ranks;
  };
  std::vector<size_t> seg_to_group(segments_.size(), kNoGroup);
  std::vector<SegmentGroup> groups;
  groups.reserve(std::min(count, segments_.size()));
  bool interleaved = false;
  size_t prev_group = kNoGroup;
  for (uint32_t rank = 0; rank < count; ++rank) {
    const size_t segment = winners[offset_ + rank].segment;
    size_t group_idx = seg_to_group[segment];
    if (group_idx == kNoGroup) {
      group_idx = groups.size();
      seg_to_group[segment] = group_idx;
      groups.push_back(SegmentGroup{segment, {}});
    } else if (group_idx != prev_group) {
      interleaved = true;
    }
    groups[group_idx].ranks.push_back(rank);
    prev_group = group_idx;
  }

  std::array<uint32_t, kBatchRows> take_indices;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  std::vector<int> rows;
  batches.reserve(groups.size());
  rows.reserve(count);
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
  return arrow::Status::OK();
}

}  // namespace zvec::sqlengine
