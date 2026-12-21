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

#include "chunked_file_writer.h"
#include <fstream>
#include <arrow/ipc/writer.h>
#include <parquet/arrow/writer.h>
#include <parquet/exception.h>
#include <zvec/ailego/logger/logger.h>
#include "parquet_write_batch.h"


namespace zvec {

class IpcChunkedWriter : public ChunkedFileWriter {
 public:
  static arrow::Result<std::unique_ptr<IpcChunkedWriter>> Make(
      const std::string &path, const std::shared_ptr<arrow::Schema> &schema) {
    ARROW_ASSIGN_OR_RAISE(auto out_file,
                          arrow::io::FileOutputStream::Open(path));

    std::shared_ptr<arrow::ipc::RecordBatchWriter> writer;
    ARROW_ASSIGN_OR_RAISE(writer, arrow::ipc::MakeFileWriter(out_file, schema));

    return std::make_unique<IpcChunkedWriter>(schema, std::move(out_file),
                                              std::move(writer));
  }

  IpcChunkedWriter(std::shared_ptr<arrow::Schema> schema,
                   std::shared_ptr<arrow::io::FileOutputStream> out_file,
                   std::shared_ptr<arrow::ipc::RecordBatchWriter> writer)
      : ChunkedFileWriter(std::move(schema)),
        out_file_(std::move(out_file)),
        writer_(std::move(writer)) {}

  arrow::Status write(const arrow::RecordBatch &batch) override {
    return writer_->WriteRecordBatch(batch);
  }

  arrow::Status write(const arrow::Table &table) override {
    return writer_->WriteTable(table);
  }

  arrow::Status close() override {
    ARROW_RETURN_NOT_OK(writer_->Close());
    return out_file_->Close();
  }

 private:
  std::shared_ptr<arrow::io::FileOutputStream> out_file_;
  std::shared_ptr<arrow::ipc::RecordBatchWriter> writer_;
};


class ParquetChunkedWriter : public ChunkedFileWriter {
 public:
  static arrow::Result<std::unique_ptr<ParquetChunkedWriter>> Make(
      const std::string &path, const std::shared_ptr<arrow::Schema> &schema) {
    ARROW_ASSIGN_OR_RAISE(auto out_file,
                          arrow::io::FileOutputStream::Open(path));

    ARROW_ASSIGN_OR_RAISE(auto writer,
                          detail::ParquetBatchWriter::Open(*schema, out_file));
    return std::make_unique<ParquetChunkedWriter>(schema, std::move(out_file),
                                                  std::move(writer));
  }

  ParquetChunkedWriter(std::shared_ptr<arrow::Schema> schema,
                       std::shared_ptr<arrow::io::FileOutputStream> out_file,
                       std::shared_ptr<parquet::arrow::FileWriter> writer)
      : ChunkedFileWriter(std::move(schema)),
        out_file_(std::move(out_file)),
        writer_(std::move(writer)) {}

  arrow::Status write(const arrow::RecordBatch &batch) override {
    return batch_writer_.write(writer_.get(), batch);
  }

  arrow::Status write(const arrow::Table &table) override {
    return batch_writer_.write(writer_.get(), table);
  }

  arrow::Status close() override {
    ARROW_RETURN_NOT_OK(batch_writer_.close(writer_.get()));
    return out_file_->Close();
  }

 private:
  std::shared_ptr<arrow::io::FileOutputStream> out_file_;
  std::shared_ptr<parquet::arrow::FileWriter> writer_;
  detail::ParquetBatchWriter batch_writer_;
};


arrow::Result<ChunkedFileWriter::Ptr> ChunkedFileWriter::OpenChecked(
    const std::string &file_path, const std::shared_ptr<arrow::Schema> &schema,
    FileFormat format) {
  switch (format) {
    case FileFormat::IPC:
      return IpcChunkedWriter::Make(file_path, schema);
    case FileFormat::PARQUET:
      return ParquetChunkedWriter::Make(file_path, schema);
    default:
      return arrow::Status::Invalid("Unsupported format");
  }
}

ChunkedFileWriter::Ptr ChunkedFileWriter::Open(
    const std::string &file_path, const std::shared_ptr<arrow::Schema> &schema,
    FileFormat format) {
  auto writer = OpenChecked(file_path, schema, format);
  if (!writer.ok()) {
    LOG_ERROR("Failed to open writer: %s", writer.status().ToString().c_str());
    return nullptr;
  }
  return std::move(writer).ValueOrDie();
}

}  // namespace zvec
