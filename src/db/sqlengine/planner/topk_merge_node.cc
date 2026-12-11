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

constexpr uint64_t kChildBackpressureLowBytes = 16 * 1024;
constexpr uint64_t kChildBackpressureHighBytes = 32 * 1024;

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

Result<std::shared_ptr<TopKMergeNode>> TopKMergeNode::Create(
    std::vector<PlanInfo::Ptr> plans, std::vector<Segment::Ptr> segments,
    QueryInfo::Ptr output, bool descending, ailego::ThreadPool *pool) {
  if (segments.empty()) {
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema: no segments"));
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
  try {
    return std::make_shared<TopKMergeNode>(
        PrivateTag{}, std::move(plans), std::move(segments), std::move(output),
        descending, pool, std::move(schema), std::move(scalar_fields),
        std::move(vector_fields));
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "TopK merge workspace allocation failed"));
  }
}

TopKMergeNode::TopKMergeNode(PrivateTag, std::vector<PlanInfo::Ptr> plans,
                             std::vector<Segment::Ptr> segments,
                             QueryInfo::Ptr output, bool descending,
                             ailego::ThreadPool *pool,
                             std::shared_ptr<arrow::Schema> schema,
                             std::vector<std::string> scalar_fields,
                             std::vector<FieldAndSchema> vector_fields)
    : plans_(std::move(plans)),
      segments_(std::move(segments)),
      output_(std::move(output)),
      candidates_(output_->query_topn(), descending),
      pool_(pool),
      schema_(std::move(schema)),
      scalar_fields_(std::move(scalar_fields)),
      vector_fields_(std::move(vector_fields)) {}

arrow::Status TopKMergeNode::collect(size_t segment,
                                     arrow::RecordBatchReader *reader) {
  uint64_t ordinal = 0;
  for (;;) {
    std::shared_ptr<arrow::RecordBatch> batch;
    ARROW_RETURN_NOT_OK(reader->ReadNext(&batch));
    if (!batch) break;
    auto rows = batch->GetColumnByName(LOCAL_ROW_ID);
    auto scores = batch->GetColumnByName(FIELD_SCORE);
    if (!rows || !scores || rows->type_id() != arrow::Type::INT32 ||
        scores->type_id() != arrow::Type::FLOAT || rows->null_count() ||
        scores->null_count())
      return arrow::Status::Invalid("Invalid rank-only result batch");
    const auto &row_array = static_cast<const arrow::Int32Array &>(*rows);
    const auto &score_array = static_cast<const arrow::FloatArray &>(*scores);
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
      if (row_array.Value(i) < 0)
        return arrow::Status::Invalid("Negative local row ID");
      RankedDoc row{segment, ordinal++, row_array.Value(i),
                    score_array.Value(i)};
      candidates_.offer(row);
    }
  }
  return reader->Close();
}

arrow::Status TopKMergeNode::prepare() {
  if (!output_->query_topn()) return arrow::Status::OK();
  const PlanInfo::ReaderOptions child_options{
      arrow::acero::BackpressureOptions{kChildBackpressureLowBytes,
                                        kChildBackpressureHighBytes},
      /*use_threads=*/false};
  // Keep only a window of searches in flight. Each child reader uses explicit
  // backpressure and a serial executor so unread segments do not queue all
  // rank batches ahead of collection; completed plans are released immediately.
  const size_t window_limit =
      pool_ ? std::max(size_t{1}, pool_->count()) : size_t{1};
  for (size_t end = plans_.size(); end > 0;) {
    const size_t count = std::min(window_limit, end);
    std::vector<Result<std::unique_ptr<arrow::RecordBatchReader>>> readers(
        count);
    std::vector<std::exception_ptr> exceptions(count);
    auto start = [&](size_t i) {
      try {
        readers[i] = plans_[end - 1 - i]->execute_to_reader(child_options);
      } catch (...) {
        exceptions[i] = std::current_exception();
      }
    };
    // Only run inline when there is no pool or the caller is already on this
    // pool (avoiding wait_finish deadlock). Single-segment windows from
    // external callers still submit to the pool so concurrency limits and CPU
    // affinity are respected.
    if (!pool_ || pool_->count() == 0 || pool_->indexof_this() >= 0) {
      for (size_t i = 0; i < count; ++i) start(i);
    } else {
      auto group = pool_->make_group();
      try {
        for (size_t i = 0; i < count; ++i) group->execute(start, i);
      } catch (...) {
        group->wait_finish();
        throw;
      }
      group->wait_finish();
    }
    for (const auto &exception : exceptions) {
      if (exception) std::rethrow_exception(exception);
    }
    for (size_t i = 0; i < count; ++i) {
      const size_t segment = end - 1 - i;
      if (!readers[i]) {
        const auto &error = readers[i].error();
        if (error.code() == StatusCode::RESOURCE_EXHAUSTED)
          return arrow::Status::OutOfMemory(error.message());
        return arrow::Status::ExecutionError(error.message());
      }
      ARROW_RETURN_NOT_OK(collect(segment, readers[i].value().get()));
      readers[i].value().reset();
      plans_[segment].reset();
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

arrow::AsyncGenerator<std::optional<arrow::compute::ExecBatch>>
TopKMergeNode::gen() {
  using Batch = std::optional<arrow::compute::ExecBatch>;
  auto oom_fallback = arrow::Future<Batch>::MakeFinished(
      arrow::Status::OutOfMemory("Global topK workspace allocation failed"));
  auto exec_fallback = arrow::Future<Batch>::MakeFinished(
      arrow::Status::ExecutionError("Global topK execution failed"));
  return [self = shared_from_this(), oom_fallback = std::move(oom_fallback),
          exec_fallback = std::move(exec_fallback)]() -> arrow::Future<Batch> {
    try {
      if (!self->prepared_) {
        auto status = self->prepare();
        self->plans_.clear();
        if (!status.ok()) return arrow::Future<Batch>::MakeFinished(status);
        self->prepared_ = true;
      }
      if (self->offset_ == self->winners().size())
        return arrow::Future<Batch>::MakeFinished(std::nullopt);
      auto result = self->materialize();
      if (!result.ok())
        return arrow::Future<Batch>::MakeFinished(result.status());
      return arrow::Future<Batch>::MakeFinished(
          arrow::compute::ExecBatch(**result));
    } catch (const std::bad_alloc &) {
      self->plans_.clear();
      return oom_fallback;
    } catch (const std::exception &error) {
      self->plans_.clear();
      try {
        return arrow::Future<Batch>::MakeFinished(
            arrow::Status::ExecutionError(error.what()));
      } catch (...) {
        return oom_fallback;
      }
    } catch (...) {
      self->plans_.clear();
      return exec_fallback;
    }
  };
}

}  // namespace zvec::sqlengine
