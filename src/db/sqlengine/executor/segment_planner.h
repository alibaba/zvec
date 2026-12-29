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

#include <cstddef>
#include <optional>
#include <utility>
#include <arrow/compute/expression.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"
#include "db/sqlengine/executor/filter_expr_builder.h"
#include "db/sqlengine/planner/optimizer.h"

namespace zvec::sqlengine {

// Per-segment filter plan produced by SegmentPlanner. Owns its segment-local
// QueryInfo (cloned only when rewrites can diverge across segments) and an
// unbound Arrow compute::Expression so each worker binds its own independent
// KernelState at execution time.
struct PreparedSegment {
  Segment::Ptr segment;
  QueryInfo::Ptr query_info;
  std::optional<arrow::compute::Expression> forward_expr;
  bool inverted_only_to_forward_only{false};
};

// Query-scoped helper shared by ranked (vector/FTS) and scalar executors to
// prepare one segment at a time while letting each executor keep its own
// scheduling policy (eager all-segment tasks vs. lazy / windowed scan).
class SegmentPlanner {
 public:
  SegmentPlanner(const CollectionSchema &schema,
                 const QueryInfo::Ptr &base_query_info, size_t segment_count)
      : schema_(schema),
        base_query_info_(base_query_info),
        clone_per_segment_((segment_count > 1) &&
                           (base_query_info_->invert_cond() != nullptr)) {
    if (base_query_info_->invert_cond() != nullptr) {
      optimizer_ = InvertCondOptimizer::CreateInvertCondOptimizer(
          const_cast<CollectionSchema *>(&schema_));
    }
  }

  Result<PreparedSegment> prepare(const Segment::Ptr &segment) {
    PreparedSegment out;
    out.segment = segment;
    out.query_info =
        clone_per_segment_ ? base_query_info_->clone() : base_query_info_;

    const bool only_invert_before_opt =
        out.query_info->invert_cond() != nullptr &&
        out.query_info->filter_cond() == nullptr;
    bool rewritten = false;
    if (optimizer_ && out.query_info->invert_cond()) {
      rewritten = optimizer_->optimize(segment.get(), out.query_info.get());
      LOG_DEBUG(
          "Segment filter plan. collection[%s] segment[%zu] "
          "invert_to_forward_rewrite[%s] has_invert_filter[%d] "
          "has_forward_filter[%d]",
          schema_.name().c_str(), static_cast<size_t>(segment->id()),
          rewritten ? "applied" : "unchanged",
          out.query_info->invert_cond() != nullptr,
          out.query_info->filter_cond() != nullptr);
    }
    const bool only_forward_after_opt =
        out.query_info->invert_cond() == nullptr &&
        out.query_info->filter_cond() != nullptr;
    out.inverted_only_to_forward_only =
        only_invert_before_opt && only_forward_after_opt;

    if (out.query_info->filter_cond()) {
      if (!rewritten && cached_base_filter_.has_value()) {
        out.forward_expr = *cached_base_filter_;
      } else {
        auto parsed = FilterExprBuilder::Build(
            schema_, out.query_info->filter_cond().get());
        if (!parsed) {
          LOG_ERROR("Parse filter failed: %s", parsed.error().c_str());
          return tl::make_unexpected(parsed.error());
        }
        if (!rewritten) {
          cached_base_filter_ = parsed.value();
        }
        out.forward_expr = std::move(parsed.value());
      }
    }
    return out;
  }

 private:
  const CollectionSchema &schema_;
  QueryInfo::Ptr base_query_info_;
  bool clone_per_segment_{false};
  Optimizer::Ptr optimizer_;
  // Cache ONLY the unbound base Arrow compute::Expression for segments where
  // InvertCondOptimizer did not rewrite filter_cond. Every segment still binds
  // and initializes its own independent KernelState at execution time.
  std::optional<arrow::compute::Expression> cached_base_filter_;
};

}  // namespace zvec::sqlengine
