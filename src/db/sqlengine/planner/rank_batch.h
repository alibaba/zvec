// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <memory>
#include <arrow/api.h>
#include "db/index/column/common/index_results.h"

namespace zvec {

class FtsIndexResults;

namespace sqlengine {

std::shared_ptr<arrow::Schema> MakeRankBatchSchema();

// Rank-only recall output has no nulls. Share one backing allocation
// between rows and scores instead of growing two builders and null bitmaps.
// Each slice retains the backing, including after the producing node dies.
arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeRankBatch(
    const FtsIndexResults &results, size_t offset, size_t max_rows,
    const std::shared_ptr<arrow::Schema> &schema, arrow::MemoryPool *pool);

arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeRankBatch(
    IndexResults::Iterator &iter, size_t max_rows,
    const std::shared_ptr<arrow::Schema> &schema, arrow::MemoryPool *pool);

}  // namespace sqlengine
}  // namespace zvec
