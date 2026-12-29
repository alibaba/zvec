// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <arrow/record_batch.h>
#include <parquet/metadata.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>

namespace zvec::detail {

// Normal checkpoints and private WAL replay use the same column encoder.
// Live writes retain their input for reads and retry. Recovery can transfer
// ownership and release each source column before assembling its last page.
class ParquetEncoder {
 public:
  using RecordBatchPtr = std::shared_ptr<arrow::RecordBatch>;

  ParquetEncoder();
  arrow::Status open(std::shared_ptr<arrow::io::OutputStream> sink,
                     const arrow::Schema &schema);
  static arrow::Result<size_t> group_bound(const RecordBatchPtr &batch);
  arrow::Status write(RecordBatchPtr batch);
  arrow::Status finish_group();
  arrow::Status close();
  arrow::Status check_close();

 private:
  arrow::Result<bool> has_wide_value(const arrow::Array &values) const;
  arrow::Status write_slice(RecordBatchPtr batch, int64_t size);

  const int64_t target;
  int64_t rows = 0;
  int64_t buffered = 0;
  ailego::BudgetedVector<ailego::BudgetedVector<std::shared_ptr<arrow::Array>>>
      chunks;
  std::shared_ptr<arrow::io::OutputStream> out;
  std::shared_ptr<parquet::SchemaDescriptor> descr;
  std::shared_ptr<parquet::WriterProperties> regular;
  std::unique_ptr<parquet::FileMetaDataBuilder> metadata;
};

}  // namespace zvec::detail
