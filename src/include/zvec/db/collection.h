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

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <zvec/db/doc_iterator.h>
#include <zvec/db/options.h>
#include <zvec/db/query.h>
#include <zvec/db/stats.h>
#include <zvec/db/status.h>
#include <zvec/export.h>

namespace zvec {

class ZVEC_API Collection {
 public:
  using Ptr = std::shared_ptr<Collection>;

  /**
   * @brief Create and open a collection.
   *
   * @param path The path to the collection.
   * @param schema The schema of the collection.
   * @param option The options of the collection.
   * @return The collection OR an error.
   */
  static Result<Ptr> CreateAndOpen(const std::string &path,
                                   const CollectionSchema &schema,
                                   const CollectionOptions &option);

  /**
   * @brief Open an existing collection.
   *
   * @param path The path to the collection.
   * @param option The options of the collection.
   * @return The collection OR an error.
   */
  static Result<Ptr> Open(const std::string &path,
                          const CollectionOptions &option);

  virtual ~Collection();

 public:
  virtual Status close() = 0;

  virtual Status destroy() = 0;

  virtual Status flush() = 0;

  //! Sync pending records in the active WAL file without creating a checkpoint.
  virtual Status sync_wal() = 0;

  virtual Result<std::string> path() const = 0;

  virtual Result<CollectionStats> stats() const = 0;

  virtual Result<CollectionSchema> schema() const = 0;

  virtual Result<CollectionOptions> options() const = 0;

 public:
  virtual Status create_index(
      const std::string &column_name, const IndexParams::Ptr &index_params,
      const CreateIndexOptions &options = CreateIndexOptions{0}) = 0;

  virtual Status drop_index(const std::string &column_name) = 0;

  // Optimizing a collection with legacy RocksDB FTS indexes also upgrades
  // its writer and disk format. Older releases cannot reopen it, even if
  // later compaction fails. Back up the closed collection directory first.
  // To downgrade, restore that backup and replay subsequent changes.
  // Legacy terms over 4,000 bytes must be reindexed before upgrading.
  // The new writer accepts serialized rows up to 64 MiB minus 84 bytes.
  //
  // An overlapping optimize on this collection immediately returns
  // FAILED_PRECONDITION, even while the first call waits for maintenance
  // or cleans up after cancellation.
  virtual Status optimize(const OptimizeOptions &options = OptimizeOptions{
                              0}) = 0;

  virtual Status add_column(const FieldSchema::Ptr &column_schema,
                            const std::string &expression,
                            const AddColumnOptions &options = AddColumnOptions{
                                0}) = 0;

  virtual Status drop_column(const std::string &column_name) = 0;

  virtual Status alter_column(
      const std::string &column_name, const std::string &rename,
      const FieldSchema::Ptr &new_column_schema = nullptr,
      const AlterColumnOptions &options = AlterColumnOptions{0}) = 0;

  virtual Result<WriteResults> insert(std::vector<Doc> &docs) = 0;

  virtual Result<WriteResults> upsert(std::vector<Doc> &docs) = 0;

  virtual Result<WriteResults> update(std::vector<Doc> &docs) = 0;

  virtual Result<WriteResults> delete_(const std::vector<std::string> &pks) = 0;

  virtual Status delete_by_filter(const std::string &filter) = 0;

  virtual Result<DocPtrList> query(const SearchQuery &query) const = 0;

  virtual Result<DocPtrList> query(const MultiQuery &query) const = 0;

  // Single-target query returning internal numeric IDs and optional scores.
  // Requires a read-only collection. Dense queries without user filters use
  // the specialized low-latency path; other query shapes fall back to query()
  // semantics. Result-field materialization is not supported. Use
  // resolve_internal_ids() to obtain user primary keys.
  virtual Result<InternalIdsQueryResult> query_internal_ids(
      const SearchQuery &query, bool return_scores = false) const = 0;

  // Resolve internal numeric IDs against the same read-only collection
  // snapshot. Result positions are preserved; -1, deleted, or unknown IDs
  // resolve to nullopt.
  virtual Result<std::vector<std::optional<std::string>>> resolve_internal_ids(
      const std::vector<int64_t> &ids) const = 0;

  virtual Result<GroupResults> group_by_query(
      const GroupByVectorQuery &query) const = 0;

  virtual Result<DocPtrMap> fetch(const std::vector<std::string> &pks,
                                  const std::optional<std::vector<std::string>>
                                      &output_fields = std::nullopt,
                                  bool include_vector = true) const = 0;

  // Create a document iterator over an isolated snapshot taken at call time
  // (on writable collections this seals the current writing segment).
  // While any iterator is open, schema DDL (create/drop index,
  // add/alter/drop column), destroy and close return an error (only the
  // destructor path waits for open iterators), and optimize fails at its
  // start; conversely this call fails while a maintenance operation is
  // running. Concurrent iterator creation is allowed. Flush, writes and
  // queries are not affected. The collection must outlive its iterators.
  virtual Result<DocIterator::Ptr> create_iterator(
      const IteratorOptions &options = {}) = 0;

 public:
  //! Debug-only: retrieve the storage mode string of an HNSW index on the
  //! given vector column. Returns one of {"mmap", "buffer_pool",
  //! "contiguous"}. Returns an error Status when the column does not exist,
  //! has no index, or the index is not an HNSW index. Intended for
  //! introspection and testing; not part of the stable public API.
  virtual Result<std::string> debug_get_hnsw_storage_mode(
      const std::string &column_name) const = 0;

  // Request cancellation of the currently running optimize on this collection.
  // Returns true if this request was accepted before publication began. An
  // optimize that is still waiting for another maintenance operation is not
  // running yet, so the request returns false and does not affect it. The
  // optimize call waits for its build tasks and cleanup before returning
  // CANCELLED. If removing an unpublished vector index file fails, a later
  // optimize or writable open retries removal. Some steps notice the request
  // only when they finish: sealing buffered writes, synchronous I/O, training
  // or building an IVF, IVF_RABITQ or DiskANN index, and training the
  // HNSW_RABITQ quantizer. Build tasks queued behind other work in the shared
  // optimize thread pool can also delay the return. A completed seal is
  // retained. An idle collection or a repeated request returns false. A
  // subsequent optimize starts with a fresh cancellation state. The caller must
  // keep the collection alive throughout the call.
  virtual bool cancel_optimize() noexcept {
    return false;
  }
};

}  // namespace zvec
