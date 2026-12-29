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

#include "column_merging_reader.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <arrow/array.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/table.h>
#include "db/index/storage/lazy_record_batch_reader.h"

namespace zvec {

std::shared_ptr<ColumnMergingReader> ColumnMergingReader::Make(
    const std::shared_ptr<arrow::Schema> &target_schema,
    std::vector<std::shared_ptr<arrow::ipc::RecordBatchReader>>
        &&input_readers) {
  return std::make_shared<ColumnMergingReader>(target_schema,
                                               std::move(input_readers));
}

ColumnMergingReader::ColumnMergingReader(
    const std::shared_ptr<arrow::Schema> &target_schema,
    std::vector<std::shared_ptr<arrow::ipc::RecordBatchReader>> &&input_readers)
    : target_schema_(target_schema), input_readers_(std::move(input_readers)) {
  current_batches_.resize(input_readers_.size());
  std::fill(current_batches_.begin(), current_batches_.end(), nullptr);
  current_batch_offsets_.resize(input_readers_.size(), 0);
}

std::shared_ptr<arrow::Schema> ColumnMergingReader::schema() const {
  return target_schema_;
}

arrow::Status ColumnMergingReader::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *out) {
  *out = nullptr;

  if (!has_more_) {
    return arrow::Status::OK();
  }

  bool all_null = true;
  bool any_null = false;
  int64_t output_rows = std::numeric_limits<int64_t>::max();
  for (;;) {
    // Include unconsumed slices even when their readers come later in the list.
    output_rows = std::numeric_limits<int64_t>::max();
    for (size_t i = 0; i < current_batches_.size(); ++i) {
      if (!current_batches_[i]) continue;
      const int64_t remaining_rows =
          current_batches_[i]->num_rows() - current_batch_offsets_[i];
      if (remaining_rows <= 0) {
        return arrow::Status::Invalid(
            "Input reader has an invalid batch offset");
      }
      output_rows = std::min(output_rows, remaining_rows);
    }

    all_null = true;
    any_null = false;
    bool downgraded = false;
    for (size_t i = 0; i < input_readers_.size(); ++i) {
      auto &batch = current_batches_[i];
      while (!batch) {
        // A streaming decoder shares the budget with its siblings. Only
        // decode as far as the next merge boundary, without splitting cache
        // hits.
        auto *reader = input_readers_[i].get();
        auto *parquet = output_rows < kMaxRecordBatchNumRows
                            ? dynamic_cast<ParquetRecordBatchReader *>(reader)
                            : nullptr;
        auto status = parquet ? parquet->read_next(&batch, output_rows)
                              : reader->ReadNext(&batch);
        if (!status.ok()) {
          if (status.IsOutOfMemory()) {
            // Release pinned full-column state or shrink unconsumed streaming
            // batches on sibling Parquet readers and reposition them to
            // emitted_rows_. Only retry when at least one reader strictly
            // downgrades along the finite ladder.
            for (size_t k = 0; k < input_readers_.size(); ++k) {
              auto *sibling = dynamic_cast<ParquetRecordBatchReader *>(
                  input_readers_[k].get());
              if (!sibling) continue;
              const int64_t held_rows =
                  current_batches_[k] ? current_batches_[k]->num_rows() : 0;
              if (sibling->downgrade_to_streaming(emitted_rows_, held_rows)) {
                current_batches_[k].reset();
                current_batch_offsets_[k] = 0;
                downgraded = true;
              }
            }
            if (downgraded) break;
          }
          return status;
        }
        if (!batch) break;
        if (batch->num_rows() == 0) batch.reset();
      }
      if (downgraded) break;
      if (!batch) {
        any_null = true;
      } else {
        all_null = false;
        output_rows = std::min(output_rows, batch->num_rows());
      }
    }
    if (!downgraded) break;
  }

  if (all_null) {
    has_more_ = false;
    return arrow::Status::OK();
  }
  if (any_null) {
    return arrow::Status::Invalid(
        "Input readers have inconsistent total row counts");
  }

  // Build each column
  std::vector<std::shared_ptr<arrow::Array>> columns;
  columns.reserve(target_schema_->num_fields());

  for (int i = 0; i < target_schema_->num_fields(); ++i) {
    auto field = target_schema_->field(i);
    std::shared_ptr<arrow::Array> col_array = nullptr;

    // Try to find this column from any batch
    for (size_t reader_idx = 0; reader_idx < current_batches_.size();
         ++reader_idx) {
      const auto &batch = current_batches_[reader_idx];
      if (!batch) continue;
      int col_idx = batch->schema()->GetFieldIndex(field->name());
      // The string primary key and a legacy numeric DDL column can have
      // the same name in two readers for the same row range.
      if (col_idx != -1 &&
          batch->column(col_idx)->type_id() == field->type()->id()) {
        col_array = batch->column(col_idx)->Slice(
            current_batch_offsets_[reader_idx], output_rows);
        break;
      }
    }

    if (!col_array) {
      return arrow::Status::Invalid(
          "Failed to find column in any input reader: ", field->name());
    }

    columns.push_back(std::move(col_array));
  }

  // Construct final batch
  *out =
      arrow::RecordBatch::Make(target_schema_, output_rows, std::move(columns));
  if (!*out) {
    return arrow::Status::Invalid("Failed to create merged record batch");
  }

  for (size_t i = 0; i < current_batches_.size(); ++i) {
    current_batch_offsets_[i] += output_rows;
    if (current_batch_offsets_[i] == current_batches_[i]->num_rows()) {
      current_batches_[i] = nullptr;
      current_batch_offsets_[i] = 0;
    }
  }
  emitted_rows_ += output_rows;

  return arrow::Status::OK();
}

}  // namespace zvec
