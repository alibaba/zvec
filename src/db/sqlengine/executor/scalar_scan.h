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
#include <vector>
#include <zvec/db/doc.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"

namespace zvec::sqlengine {

// Native scalar scan executor (InvertScan + ForwardScan) without Acero.
// Traverses segments lazily in reverse order (matching legacy SegmentNode
// order), performing per-segment optimization and planning on demand and
// stopping as soon as the global topn quota is satisfied.
class ScalarScanExecutor {
 public:
  static Result<DocPtrList> execute(const CollectionSchema &schema,
                                    const std::vector<Segment::Ptr> &segments,
                                    const QueryInfo::Ptr &base_query_info);

  // Fast ID-only execution path for internal delete_by_filter queries:
  // skips Doc / pk / shared_ptr materialization and returns matching
  // GLOBAL_DOC_ID values directly.
  static Result<std::vector<uint64_t>> execute_doc_ids(
      const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
      const QueryInfo::Ptr &base_query_info);
};

}  // namespace zvec::sqlengine
