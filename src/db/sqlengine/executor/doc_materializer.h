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
#include <cstdint>
#include <vector>
#include <arrow/record_batch.h>
#include <zvec/db/doc.h>
#include <zvec/db/status.h>
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"

namespace zvec::sqlengine {

struct RowTarget {
  size_t segment{0};
  int32_t row{0};
  float score{0.0f};
  size_t out_idx{0};
};

class DocMaterializer {
 public:
  // Materialize all winning row targets directly into pre-allocated `out_docs`
  // slots (out_docs[target.out_idx]). Works uniformly for both DocPtrList and
  // GroupResults (in-place Doc elements without shared_ptr overhead).
  static Status materialize(const std::vector<Segment::Ptr> &segments,
                            const QueryInfo &query_info,
                            const std::vector<RowTarget> &targets,
                            bool write_scores, Doc *const *out_docs);

  // Materialize winning row targets from a single segment directly into
  // `out_docs[0..rows.size()-1]` (fast path avoiding cross-segment bucketing).
  static Status materialize_single_segment(const Segment &segment,
                                           const QueryInfo &query_info,
                                           const std::vector<int> &rows,
                                           const float *scores,
                                           Doc *const *out_docs);

  // Single-pass materialization for Writing/Parquet scans: writes selected row
  // offsets `rows[0..count-1]` of `batch` directly into newly appended Docs in
  // `docs` without constructing intermediate filtered RecordBatches.
  static Status materialize_batch_rows(const Segment &segment,
                                       const QueryInfo &query_info,
                                       const arrow::RecordBatch &batch,
                                       uint64_t base_row, const uint32_t *rows,
                                       size_t count, DocPtrList *docs);

  // Lightweight ID-only materialization for internal delete_by_filter queries:
  // fetches only GLOBAL_DOC_ID without constructing Doc / pk / shared_ptr.
  static Status materialize_global_doc_ids(const Segment &segment,
                                           const std::vector<int> &rows,
                                           std::vector<uint64_t> *out_ids);
};

}  // namespace zvec::sqlengine
