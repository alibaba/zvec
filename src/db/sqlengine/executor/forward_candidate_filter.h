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
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <arrow/array/array_primitive.h>
#include <arrow/compute/exec.h>
#include <arrow/compute/expression.h>
#include <arrow/memory_pool.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/db/status.h>
#include "db/index/column/inverted_column/inverted_search_result.h"
#include "db/index/common/index_filter.h"
#include "db/index/segment/forward_read_view.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/common/arrow_status.h"
#include "db/sqlengine/executor/flat_bitset.h"

namespace zvec::sqlengine {

using FilterOffsets = ailego::ConditionalBudgetedVector<uint32_t>;

constexpr size_t kMaxBfFetchBatchRows = 4096;

// Appends all `arr.length()` match bits (`validity & data`) from an Arrow
// BooleanArray into `out`. Decouples Arrow bitmap reading from FlatBitset.
void append_arrow_boolean_array(const arrow::BooleanArray &arr,
                                FlatBitset *out);

// Binds an unbound Arrow compute filter expression against `schema` and
// verifies that it produces a boolean result.
Result<arrow::compute::Expression> bind_bool_filter_expr(
    const arrow::compute::Expression &expr, const arrow::Schema &schema,
    arrow::compute::ExecContext *exec_ctx,
    const char *bind_err_prefix = "Bind forward filter failed: ",
    const char *type_err = "Forward filter expression is not boolean");

// Validates that `inv.max_id()` (when available) fits within `[0, num_rows)`
// and `INT32_MAX` without forcing a full iterator scan.
Status validate_invert_max_id(const InvertedSearchResult &inv,
                              uint64_t num_rows);

// Segment-local Arrow expression binding state kept alive across outer
// candidate batches for the same segment so predicates such as residual IN do
// not rebuild lookup tables on every batch, while remaining strictly private
// to each worker thread.
struct ArrowFilterBindState {
  explicit ArrowFilterBindState(const Segment &segment)
      : exec_ctx(segment.query_memory_pool()) {}

  arrow::compute::ExecContext exec_ctx;
  std::optional<arrow::compute::Expression> bound;
  std::shared_ptr<arrow::Schema> bound_schema;
};

// Extracts up to `max_take` non-deleted matching local row offsets from a
// RecordBatch evaluated by `bound_expr` (or all non-deleted rows if
// `bound_expr` is null).
Status extract_batch_selected_offsets(
    const arrow::RecordBatch &batch, uint64_t base_row,
    const arrow::compute::Expression *bound_expr,
    arrow::compute::ExecContext *exec_ctx, const IndexFilter *live_del,
    size_t max_take, FilterOffsets *out_offsets);

// Batch-evaluates an uncompilable `bound_expr` directly against a sealed IPC
// ForwardReadView for candidate row IDs without per-row scalar execution or
// full-column concatenation. Splits batches before Take or cross-chunk
// concatenation can exceed the byte budget or overflow 32-bit offsets.
Status filter_candidates_via_forward_view(
    const ForwardReadView &view, const arrow::compute::Expression &bound_expr,
    std::vector<uint64_t> &ids, size_t *written, ArrowFilterBindState &state);

// Batch-evaluates `unbound_expr` over fetched Arrow Tables for `candidate_ids`
// (Writing/Parquet fallback or predicates outside row_interpreter). Retries
// halved batches on Arrow CapacityError / Parquet memory-pool OutOfMemory and
// adapts subsequent batch sizes to a 32 MiB byte budget (optionally persisted
// across calls via `byte_budget_row_cap` and `bind_state`).
// Compacts matches into the input prefix. On failure, *written still counts
// the valid matches from all previously completed sub-batches.
Status filter_candidates_via_arrow_fetch(
    const Segment &segment, const std::vector<std::string> &filter_cols,
    const arrow::compute::Expression &unbound_expr,
    std::vector<int> &candidate_ids, size_t max_take, size_t max_batch_rows,
    size_t *byte_budget_row_cap, ArrowFilterBindState &bind_state,
    size_t *written);

}  // namespace zvec::sqlengine
