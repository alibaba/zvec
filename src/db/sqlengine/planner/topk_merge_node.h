// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <arrow/record_batch.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/index/column/common/index_results.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"
#include "db/sqlengine/planner/topk_candidates.h"

namespace zvec::sqlengine {

// Segment recalls feed a bounded global heap. Output fields
// (scalars and any requested vectors) are fetched only for the winners,
// in small batches, after selection is complete.
class TopKMergeNode : public arrow::RecordBatchReader {
  struct PrivateTag {};

 public:
  using RecallTask = std::function<Result<IndexResults::Ptr>()>;

  static Result<std::unique_ptr<TopKMergeNode>> Create(
      std::vector<RecallTask> tasks, std::vector<Segment::Ptr> segments,
      QueryInfo::Ptr output, bool descending, ailego::ThreadPool *pool);

  TopKMergeNode(PrivateTag, std::vector<RecallTask> tasks,
                std::vector<Segment::Ptr> segments, uint32_t topn,
                bool descending, ailego::ThreadPool *pool,
                std::shared_ptr<arrow::Schema> schema,
                std::vector<std::string> scalar_fields,
                std::vector<FieldAndSchema> vector_fields);

  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }
  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override;
  arrow::Status Close() override;

 private:
  arrow::Status read_next(std::shared_ptr<arrow::RecordBatch> *batch);
  arrow::Status prepare();
  arrow::Status collect(size_t segment, IndexResults &results);
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> materialize();
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> fetch(
      size_t segment, const std::vector<int> &rows,
      std::shared_ptr<arrow::Array> scores) const;

  std::vector<RecallTask> tasks_;
  std::vector<Segment::Ptr> segments_;
  uint32_t topn_;
  TopKCandidates candidates_;
  const auto &winners() const {
    return candidates_.rows();
  }
  ailego::ThreadPool *pool_;
  std::shared_ptr<arrow::Schema> schema_;
  std::vector<std::string> scalar_fields_;
  std::vector<FieldAndSchema> vector_fields_;
  size_t offset_{0};
};

}  // namespace zvec::sqlengine
