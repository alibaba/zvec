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
  current_batch_offsets_.resize(input_readers_.size(), 0);

  // Bind once in the original input order, including repeated output fields.
  sources_.resize(target_schema_->num_fields());
  for (size_t i = 0; i < input_readers_.size(); ++i) {
    const auto schema = input_readers_[i]->schema();
    for (int j = 0; j < schema->num_fields(); ++j) {
      const auto &name = schema->field(j)->name();
      if (schema->GetFieldIndex(name) != j) continue;
      for (int output : target_schema_->GetAllFieldIndices(name)) {
        if (sources_[output].column < 0) sources_[output] = {i, j};
      }
    }
  }
}

std::shared_ptr<arrow::Schema> ColumnMergingReader::schema() const {
  return target_schema_;
}

arrow::Result<int64_t> ColumnMergingReader::load_batches(size_t &failed) {
  // Include unconsumed slices even when their readers come later in the list.
  int64_t output_rows = std::numeric_limits<int64_t>::max();
  for (size_t i = 0; i < current_batches_.size(); ++i) {
    if (!current_batches_[i]) continue;
    const int64_t remaining_rows =
        current_batches_[i]->num_rows() - current_batch_offsets_[i];
    if (remaining_rows <= 0) {
      return arrow::Status::Invalid("Input reader has an invalid batch offset");
    }
    output_rows = std::min(output_rows, remaining_rows);
  }

  size_t finished = 0;
  const auto count = input_readers_.size();
  for (size_t i = 0; i < count; ++i) {
    auto &batch = current_batches_[i];
    if (batch) continue;
    // Limit streaming to the next merge boundary without splitting cache hits.
    auto *reader = input_readers_[i].get();
    const auto limit =
        stream_limit_ ? std::min(stream_limit_, output_rows) : output_rows;
    auto *parquet = limit < kMaxRecordBatchNumRows
                        ? dynamic_cast<ParquetRecordBatchReader *>(reader)
                        : nullptr;
    do {
      auto status = parquet ? parquet->read_next(&batch, limit)
                            : reader->ReadNext(&batch);
      if (!status.ok()) {
        failed = i;
        return status;
      }
    } while (batch && !batch->num_rows());
    if (batch) {
      output_rows = std::min(output_rows, batch->num_rows());
    } else {
      ++finished;
    }
  }

  if (finished == input_readers_.size()) return 0;
  if (finished) {
    return arrow::Status::Invalid(
        "Input readers have inconsistent total row counts");
  }
  return output_rows;
}

bool ColumnMergingReader::retry_columns(size_t failed) {
  if (input_readers_.size() < 2 || stream_limit_ == 1) return false;

  if (!stream_limit_) {
    // Only buffered Parquet scans can reopen at a logical row.
    for (const auto &reader : input_readers_) {
      auto *p = dynamic_cast<ParquetRecordBatchReader *>(reader.get());
      if (!p || !p->buffered() || !p->schema()->num_fields()) return false;
    }

    // Give the failed file first use of the budget. Independent columns
    // keep cheap cache hits even when a sibling has to stream.
    decltype(input_readers_) columns;
    std::vector<size_t> starts(input_readers_.size());
    auto append = [&](size_t i) {
      starts[i] = columns.size();
      auto &file = static_cast<ParquetRecordBatchReader &>(*input_readers_[i]);
      const int count = file.schema()->num_fields();
      if (count == 1) {
        columns.push_back(input_readers_[i]);
      } else {
        for (int j = 0; j < count; ++j)
          columns.push_back(
              std::make_shared<ParquetRecordBatchReader>(file, j));
      }
    };
    append(failed);
    for (size_t i = 0; i < input_readers_.size(); ++i) {
      if (i != failed) append(i);
    }
    for (auto &source : sources_) {
      if (source.column >= 0)
        source = {starts[source.reader] + source.column, 0};
    }
    input_readers_.swap(columns);
    stream_limit_ = kMaxRecordBatchNumRows;
  } else {
    // Keep the mapping and decoder order fixed. Only the stream limit falls.
    stream_limit_ = ParquetRecordBatchReader::smaller_batch_size(stream_limit_);
  }

  current_batches_.assign(input_readers_.size(), nullptr);
  current_batch_offsets_.assign(input_readers_.size(), 0);
  for (auto &reader : input_readers_) {
    static_cast<ParquetRecordBatchReader &>(*reader).restart_at(rows_emitted_);
  }
  return true;
}

arrow::Status ColumnMergingReader::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *out) {
  *out = nullptr;

  if (!has_more_) {
    return arrow::Status::OK();
  }

  size_t failed = 0;
  auto rows = load_batches(failed);
  while (rows.status().IsOutOfMemory() && retry_columns(failed)) {
    rows = load_batches(failed);
  }
  ARROW_ASSIGN_OR_RAISE(const int64_t output_rows, std::move(rows));
  if (!output_rows) {
    has_more_ = false;
    return arrow::Status::OK();
  }

  arrow::ArrayVector columns;
  columns.reserve(sources_.size());
  for (const auto &source : sources_) {
    if (source.column < 0) {
      return arrow::Status::Invalid(
          "Failed to find column in any input reader: ",
          target_schema_->field(columns.size())->name());
    }
    columns.push_back(
        current_batches_[source.reader]
            ->column(source.column)
            ->Slice(current_batch_offsets_[source.reader], output_rows));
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

  rows_emitted_ += output_rows;
  return arrow::Status::OK();
}

}  // namespace zvec
