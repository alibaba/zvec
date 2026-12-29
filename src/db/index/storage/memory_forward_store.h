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

#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>
#include <arrow/compute/api.h>
#include <arrow/table_builder.h>
#include <arrow/util/async_generator.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/db/doc.h>
#include <zvec/db/status.h>
#include "base_forward_store.h"
#include "chunked_file_writer.h"
#include "forward_write_buffer.h"
#include "store_helper.h"

namespace zvec {

namespace detail {
class ParquetEncoder;
}

/// MemForwardStore implements a forward store that keeps data in memory
/// and can flush data to disk when needed.
class MemForwardStore : public BaseForwardStore {
 public:
  /// Pointer type for MemForwardStore instances
  using Ptr = std::shared_ptr<MemForwardStore>;

  /// Constructor that initializes the store with collection schema and settings
  /// \param collection_schema The schema for the collection
  /// \param path The path where data will be stored
  /// \param format The file format for persistence
  /// \param max_cache_rows Maximum number of rows to keep in cache
  /// \param max_rows Maximum number of rows allowed in the store
  MemForwardStore(const std::shared_ptr<CollectionSchema> &collection_schema,
                  const std::string &path, const FileFormat format,
                  const uint32_t max_buffer_size = 100 * 1024 * 1024);

  virtual ~MemForwardStore() {
    close();
  }

  /// Check if the store is full
  /// \return true if the store has reached its maximum capacity
  bool is_full() {
    // Never spend a preflighted row's workspace on subsequent inserts, or
    // append to a completed file awaiting reader admission.
    return finalized_ || oversized_ ||
           (!writer_ && !encoder_ && !batches_.empty()) ||
           total_bytes() >= max_buffer_size_;
  }

  /// Open the store
  /// \return 0 on success, non-zero on failure
  Status open() override;

  /// Insert a document into the store
  /// \param doc The document to insert
  /// \return 0 on success, non-zero on failure
  Status insert(const Doc &doc);

  /// Flush cached data to disk
  /// \return 0 on success, non-zero on failure
  Status flush();

  /// Close the store and flush any remaining data
  /// \return 0 on success, non-zero on failure
  /// Keep batches readable until the segment opens its persisted reader.
  Status close(bool keep_batches = false);

 public:
  /// Get the path of the store
  /// \return The path where data is stored
  const std::string path() const {
    return path_;
  }

  /// Get the total bytes of the store
  size_t total_bytes() const {
    return total_cache_bytes_ + total_rb_bytes_;
  }

  /// Get the total number of rows in the store
  uint32_t num_rows() const {
    return num_rows_;
  }

 public:
  /// Fetch specific columns and row indices from the data source
  /// \param columns The list of column names to fetch
  /// \param indices The list of row indices to fetch
  /// \return A table containing the requested data or nullptr on failure
  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) override;

  /// Fetch specific columns and row indices from the data source
  /// \param columns The list of column names to fetch
  /// \param index The row index to fetch
  /// \return An ExecBatch containing the requested data or nullptr on failure
  ExecBatchPtr fetch(const std::vector<std::string> &columns,
                     int index) override;

  /// Scan specified columns from the data source
  /// \param columns The list of column names to scan
  /// \return A RecordBatchReader for streaming the data or nullptr on failure
  RecordBatchReaderPtr scan(const std::vector<std::string> &columns) override;

  /// Get the physical schema of the file
  /// \return A shared pointer to the arrow schema representing the physical
  /// structure of the data
  const std::shared_ptr<arrow::Schema> physic_schema() const override {
    return physic_schema_;
  }

  TablePtr get_table() override;

 private:
  friend class SegmentImpl;

  struct PreparedInsert {
    explicit PreparedInsert(std::shared_mutex &mutex) : lock(mutex) {}
    // Hold the store lock through publication. Destroy buffers before unlock.
    std::unique_lock<std::shared_mutex> lock;
    ailego::MemoryReservation memory;
    detail::ForwardWriteBuffer<Doc>::PendingPush doc;
    detail::ForwardWriteBuffer<RecordBatchPtr>::PendingPush batch;
    size_t cache_bytes{0};
    size_t batch_bytes{0};
    size_t group_bound{0};
    bool oversized{false};
  };

  using Pending = std::unique_ptr<PreparedInsert>;

  Result<Pending> prepare_insert(const Doc &doc, uint64_t doc_id);
  Status check_flush_workspace(const PreparedInsert *row = nullptr,
                               size_t wal_bytes = 0,
                               size_t released_before_flush = 0) const;
  void commit_insert(Pending prepared);
  Status open_writer();
  void reset_writer();
  Status drain_replay_batches();

  /// Create a RecordBatchBuilder for this store
  /// \return A new RecordBatchBuilder
  RecordBatchBuilderPtr create_builder(bool writing = false);

  /// Convert internal data to a RecordBatch
  /// \return A Result containing the RecordBatch or an error status
  arrow::Result<RecordBatchPtr> convert_to_record_batch(bool writing = false);

  /// Convert internal data to a Table
  /// \param columns The list of column names to include
  /// \param indices The list of row indices to include
  /// \return A Result containing the Table or an error status
  arrow::Result<TablePtr> convert_to_table(
      const std::vector<std::string> &columns, const std::vector<int> &indices);

  /// Convert internal data to a RecordBatchBuilder
  /// \param builder The builder to populate
  /// \return arrow::Status indicating success or failure
  arrow::Status convert_to_builder(RecordBatchBuilderPtr &builder,
                                   const Doc *incoming = nullptr,
                                   bool writing = false);

  /// Append a single document to a builder
  /// \param doc The document to append
  /// \param builder The builder to append into
  /// \return arrow::Status indicating success or failure
  arrow::Status append_doc_to_builder(const Doc &doc,
                                      RecordBatchBuilderPtr &builder,
                                      std::optional<uint64_t> doc_id = {});

  /// Locate the single source holding every requested row
  /// \param indices The requested row ids
  /// \param source Receives a batch containing those rows
  /// \param local_rows Receives their offsets inside that batch
  /// \return true when one source covers all of them, false otherwise
  bool locate_single_source(const std::vector<int> &indices,
                            RecordBatchPtr *source,
                            std::vector<int> *local_rows);

  /// Apply row filtering and column projection to a table
  /// \param table The table to narrow
  /// \param indices The rows to keep, empty to keep all
  /// \param columns The columns to keep, empty to keep all
  /// \return A Result containing the narrowed Table or an error status
  arrow::Result<TablePtr> apply_row_and_column_selection(
      const TablePtr &table, const std::vector<int> &indices,
      const std::vector<std::string> &columns);

  /// Validate that the requested columns exist in the schema
  /// \param columns The list of column names to validate
  /// \return true if all columns are valid, false otherwise
  bool validate(const std::vector<std::string> &columns) const;

  /// flush() without locking; callers must hold cache_mtx_ exclusively
  Status flush_locked(bool consume = false);

 private:
  /// Guards cache_, batches_ and num_rows_, which insert(), flush() and close()
  /// rewrite. Read-only accessors take it shared so readers do not serialize.
  std::shared_mutex cache_mtx_;

  /// Cache of documents waiting to be flushed
  ailego::MemoryReservation cache_memory_;
  detail::ForwardWriteBuffer<Doc> cache_;

  /// Batches of data that have been flushed
  detail::ForwardWriteBuffer<RecordBatchPtr> batches_;

  /// Collection schema
  std::shared_ptr<CollectionSchema> schema_;

  /// Physical schema
  std::shared_ptr<arrow::Schema> physic_schema_;

  /// Total RecordBatch bytes in the store
  size_t total_rb_bytes_{0};
  bool oversized_{false};

  // Physical Arrow slots are present even for fields omitted from the WAL.
  size_t row_width_{0};
  size_t variable_columns_{0};
  size_t group_bound_{0};
  size_t group_footer_bytes_{0};

  /// Total cache doc bytes
  size_t total_cache_bytes_{0};

  /// Total number of rows in the store
  uint32_t num_rows_{0};

  /// Path where data is stored
  std::string path_;

  /// File format for persistence
  FileFormat format_;

  /// Number of batches that have been flushed
  uint32_t flushed_batches_{0};

  /// Writer for chunked files
  ChunkedFileWriter::Ptr writer_;
  std::shared_ptr<detail::ParquetEncoder> encoder_;
  bool finalized_{false};


  /// Maximum size of cache, default 1MB
  uint32_t max_cache_size_{1048576};

  /// Maximum size of the buffer, default 100MB
  uint32_t max_buffer_size_{104857600};
};

}  // namespace zvec
