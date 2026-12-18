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

#include <cstdint>
#include <functional>
#include <vector>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/db/doc.h>
#include <zvec/db/query.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/index/column/common/index_results.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"
#include "db/sqlengine/planner/doc_filter.h"

namespace zvec::sqlengine {

// Unified Acero-free native query executor for all zvec query shapes:
//   - Ranked Vector (single-segment inline, multi-segment bounded window)
//   - Ranked FTS (single-segment inline, multi-segment bounded window)
//   - Ranked GroupBy Vector (lock-free GroupKeyReader + winner-only
//   materialize)
//   - Scalar InvertScan / ForwardScan (lazy reverse per-segment quota stop)
//   - Internal ID-only scan for delete_by_filter
class NativeExecutor {
 public:
  using RecallTask = std::function<Result<IndexResults::Ptr>()>;

  static Result<DocPtrList> execute(const CollectionSchema &schema,
                                    const std::vector<Segment::Ptr> &segments,
                                    QueryInfo::Ptr query_info,
                                    ailego::ThreadPool *pool = nullptr);

  static Result<GroupResults> execute_group_by(
      const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
      QueryInfo::Ptr query_info, ailego::ThreadPool *pool = nullptr);

  static Result<std::vector<uint64_t>> execute_doc_ids(
      const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
      QueryInfo::Ptr query_info, ailego::ThreadPool *pool = nullptr);

  // Synchronous per-segment recall helpers.
  static Result<IndexResults::Ptr> recall_vector(
      const Segment::Ptr &segment, const QueryInfo::Ptr &query_info,
      const DocFilter::Ptr &doc_filter);

  static Result<IndexResults::Ptr> recall_fts(const Segment::Ptr &segment,
                                              const QueryInfo::Ptr &query_info,
                                              const DocFilter::Ptr &doc_filter);

  // Bounded-window multi-segment ranked merge + direct Doc materialization.
  // Exposed for direct unit testing of window scheduling, tie-breaking, and
  // failure draining.
  static Result<DocPtrList> execute_ranked_tasks(
      std::vector<RecallTask> tasks, const std::vector<Segment::Ptr> &segments,
      const QueryInfo &output_info, bool descending, ailego::ThreadPool *pool);
};

}  // namespace zvec::sqlengine
