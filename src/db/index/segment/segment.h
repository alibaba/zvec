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

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <arrow/record_batch.h>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/common/constants.h"
#include "db/common/unpublished_artifact_guard.h"
#include "db/common/writer_preferring_shared_mutex.h"
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_indexer.h"
#include "db/index/column/inverted_column/inverted_column_indexer.h"
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/column/vector_column/combined_vector_column_indexer.h"
#include "db/index/column/vector_column/vector_column_indexer.h"
#include "db/index/common/delete_store.h"
#include "db/index/common/id_map.h"
#include "db/index/common/meta.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/forward_read_view.h"
#include "db/index/storage/base_forward_store.h"

namespace zvec {

class CombinedRecordBatchReader;

class Segment {
 public:
  using Ptr = std::shared_ptr<Segment>;

  // How one query reads forward columns. A null view selects locked
  // Segment::fetch. Schema and row count are captured together with it.
  struct ForwardReadState {
    std::shared_ptr<arrow::Schema> schema;
    uint64_t num_rows{0};
    ForwardReadView::Ptr view;
    // Persisted IPC only. Same results as get_filter() without a
    // per-candidate segment lock. The delete bitmap is still read live.
    // Null selects get_filter().
    IndexFilter::Ptr deletion_filter;
  };

  // Captures how a query reads `columns` per candidate. Persisted IPC segments
  // return an owning view over columns prepared at open, switch or DDL.
  // Writing, Parquet and segments whose preparation failed return a null view
  // (locked fetch, which reads live rows and must be protected from close/DDL).
  // `with_deletion` also requests deletion_filter.
  virtual arrow::Result<ForwardReadState> prepare_forward_read(
      const std::vector<std::string> &columns, bool with_deletion) = 0;

  static Result<Ptr> CreateAndOpen(const std::string &path,
                                   const CollectionSchema &schema,
                                   SegmentID segment_id, uint64_t min_doc_id,
                                   const IDMap::Ptr &id_map,
                                   const DeleteStore::Ptr &delete_store,
                                   const VersionManager::Ptr &version_manager,
                                   const SegmentOptions &options,
                                   bool first_fts = false);

  struct WalReplayHooks {
    // Writable collection recovery may reclaim abandoned outputs after all
    // committed stores and WAL frames validate, before replay starts writers.
    std::function<void()> before_replay;
    std::function<void(uint64_t)> after_record;
  };

  static Result<Ptr> Open(const std::string &path,
                          const CollectionSchema &schema,
                          const SegmentMeta &segment_meta,
                          const IDMap::Ptr &id_map,
                          const DeleteStore::Ptr &delete_store,
                          const VersionManager::Ptr &version_manager,
                          const SegmentOptions &options,
                          const WalReplayHooks &hooks = {});

  virtual SegmentID id() const = 0;

  virtual SegmentMeta::Ptr meta() const = 0;

  // Doc-id bounds for routing, read under the shared segment lock. Concurrent
  // callers must use this instead of min/max_doc_id() off meta(), which
  // Insert/flush() mutate.
  virtual void doc_id_range(uint64_t *min_id, uint64_t *max_id) const = 0;

  // Like doc_id_range(): total doc count read under the segment lock.
  virtual uint64_t doc_count_snapshot() const = 0;

  // Count documents visible to an optional global-doc-ID filter.
  virtual uint64_t doc_count(const IndexFilter::Ptr filter = nullptr) = 0;

  // A readable segment may still have inconsistent block counts. Never
  // retire or rewrite such a segment based on its loaded document IDs.
  virtual Status check_compaction_doc_ids() const {
    return Status::OK();
  }

  virtual bool has_record() = 0;

  // Only for a newly created, unpublished writer. Its predecessor can keep
  // accepting inserts until the collection commits the switch.
  virtual void set_initial_doc_id(uint64_t min_doc_id) = 0;

  // A writer must switch before accepting more writes if it is frozen or
  // if an interrupted dump has already sealed any individual index.
  virtual bool requires_writer_switch() const {
    return false;
  }

  // A frozen segment is checkpointed and no longer accepts appends. Its
  // indexes may still have work to do.
  virtual bool is_frozen() const {
    return false;
  }

  // ---- Schema and index mutation -----------------------------------------
  // Deferred column DDL handle for Prepare -> Commit -> Disarm -> Publish ->
  // Retire. Prepared state owns unpublished artifacts until disarm() is called.
  struct PreparedColumnChange {
    SegmentMeta::Ptr meta;
    std::function<void()> disarm;
    std::function<void()> publish;
    std::function<void()> rebuild_read_state;
    std::function<void()> release_handles;
    std::function<void()> retire;
  };

  virtual Status check_add_column_block_id_headroom(
      const FieldSchema::Ptr & /*column_schema*/) const {
    return Status::OK();
  }

  virtual Status check_alter_column_block_id_headroom(
      const std::string & /*column_name*/,
      const FieldSchema::Ptr & /*new_column_schema*/) const {
    return Status::OK();
  }

  virtual Status add_column(FieldSchema::Ptr column_schema,
                            const std::string &expression,
                            const AddColumnOptions &options,
                            PreparedColumnChange *prepared = nullptr) = 0;

  virtual Status alter_column(const std::string &column_name,
                              const FieldSchema::Ptr &new_column_schema,
                              const AlterColumnOptions &options,
                              PreparedColumnChange *prepared = nullptr) = 0;

  virtual Status drop_column(const std::string &column_name,
                             PreparedColumnChange * = nullptr) = 0;

  struct PreparedColumnCopy {
    Ptr segment;
    fts::FtsFileOwner::Pointer files;
  };

  // Run legacy numeric-column mutation only on a private, durable segment.
  // The caller preserves files after commit (also on uncertain publication).
  virtual Result<PreparedColumnCopy> prepare_column_change(
      SegmentID target, const std::function<Status(Segment *)> &change) = 0;

  virtual Status create_all_vector_indexes(
      int concurrency, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *quant_vector_indexers,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr,
      std::atomic<bool> *stop_flag = nullptr) = 0;

  virtual Status create_vector_index(
      const std::string &column, const IndexParams::Ptr &index_params,
      int concurrency, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *quant_vector_indexers,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr,
      std::atomic<bool> *stop_flag = nullptr) = 0;

  virtual Status drop_vector_index(
      const std::string &column, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      fts::FtsFileOwner::Pointer *candidate = nullptr,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) = 0;

  virtual Status reload_vector_index(
      const CollectionSchema &schema, const SegmentMeta::Ptr &segment_meta,
      const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          &vector_indexers,
      const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          &quant_vector_indexers = {}) = 0;

  // Prepare preserved file pins for a same-directory replacement. The caller
  // retires the returned owners only after the replacement is committed.
  virtual Result<std::vector<fts::FtsFileOwner::Pointer>>
  prepare_index_retirement(const SegmentMeta &replacement) = 0;

  virtual bool vector_index_ready(
      const std::string &column,
      const IndexParams::Ptr &index_params) const = 0;

  virtual bool all_vector_index_ready() const = 0;

  virtual Status create_scalar_index(
      const std::vector<std::string> &columns,
      const IndexParams::Ptr &index_params, SegmentMeta::Ptr *new_segment_meta,
      InvertedIndexer::Ptr *new_scalar_indexer,
      fts::FtsFileOwner::Pointer *candidate = nullptr,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) = 0;

  virtual Status drop_scalar_index(
      const std::vector<std::string> &columns,
      SegmentMeta::Ptr *new_segment_meta,
      InvertedIndexer::Ptr *new_scalar_indexer,
      fts::FtsFileOwner::Pointer *candidate = nullptr,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) = 0;

  virtual Status reload_scalar_index(
      const CollectionSchema &schema, const SegmentMeta::Ptr &segment_meta,
      const InvertedIndexer::Ptr &scalar_indexer) = 0;

  virtual Status create_fts_index(
      const std::string &column, const IndexParams::Ptr &index_params,
      bool use_run_writer, SegmentMeta::Ptr *new_segment_meta,
      FtsIndexer::Ptr *output_fts_indexer,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) = 0;

  virtual Status drop_fts_index(
      const std::string &column, SegmentMeta::Ptr *new_segment_meta,
      FtsIndexer::Ptr *output_fts_indexer,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) = 0;

  virtual Status reload_fts_index(const CollectionSchema &schema,
                                  const SegmentMeta::Ptr &segment_meta,
                                  const FtsIndexer::Ptr &new_fts_indexer) = 0;

  // ---- Data operations ----------------------------------------------------
  // Collection writers remain serialized while FTS prepares an invisible row.
  // When supplied, the publication lock can be released during that work and
  // reacquired before WAL, deletion, PK and row publication.
  using PublicationLock = std::unique_lock<WriterPreferringSharedMutex>;
  virtual Status drain_fts_before_switch(PublicationLock &) {
    return Status::OK();
  }
  virtual Status insert(Doc &doc, PublicationLock *publication = nullptr) = 0;

  virtual Status upsert(Doc &doc, PublicationLock *publication = nullptr) = 0;

  virtual Status update(Doc &doc, uint64_t previous_id = INVALID_DOC_ID,
                        PublicationLock *publication = nullptr) = 0;

  // NOLINTNEXTLINE(readability-identifier-naming): 'delete' is a keyword
  virtual Status Delete(const std::string &pk) = 0;

  // NOLINTNEXTLINE(readability-identifier-naming): 'delete' is a keyword
  virtual Status Delete(uint64_t g_doc_id) = 0;

  virtual Doc::Ptr fetch(uint64_t g_doc_id,
                         const std::optional<std::vector<std::string>>
                             &output_fields = std::nullopt,
                         bool include_vector = true) = 0;

  // Explicit-status document reads: distinguish a missing key (OK(nullptr))
  // from a budget refusal or other storage error.
  virtual Result<Doc::Ptr> fetch_doc_result(
      uint64_t g_doc_id,
      const std::optional<std::vector<std::string>> &output_fields =
          std::nullopt,
      bool include_vector = true) {
    return fetch(g_doc_id, output_fields, include_vector);
  }

  // Query reads must distinguish an exhausted budget from other failures.
  virtual arrow::Result<TablePtr> fetch(
      const std::vector<std::string> &columns,
      const std::vector<int> &segment_doc_ids) const = 0;

  virtual arrow::Result<ExecBatchPtr> fetch(
      const std::vector<std::string> &columns, int segment_doc_id) const = 0;

  arrow::Result<std::shared_ptr<arrow::RecordBatch>> fetch_record_batch(
      const std::vector<std::string> &columns,
      const std::vector<int> &segment_doc_ids) const;

  // Valid only while the owning collection is open read-only. Computed by
  // Open after recovery, before queries can run; not maintained for writes.
  virtual bool has_identity_doc_ids() const = 0;

  // Map segment row IDs to insertion ordinals in place; preserve -1 padding.
  virtual Status get_global_doc_ids(std::vector<int64_t> &doc_ids) const = 0;

  // Keep Segment alive while consuming the returned reader.
  virtual RecordBatchReaderPtr scan(
      const std::vector<std::string> &columns) const = 0;

  // ---- Index accessors ----------------------------------------------------
  // Keep Segment alive while using returned indexers.
  virtual CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
      const std::string &field_name) const = 0;

  virtual CombinedVectorColumnIndexer::Ptr get_quant_combined_vector_indexer(
      const std::string &field_name) const = 0;

  virtual std::vector<VectorColumnIndexer::Ptr> get_vector_indexer(
      const std::string &field_name) const = 0;

  virtual std::vector<VectorColumnIndexer::Ptr> get_quant_vector_indexer(
      const std::string &field_name) const = 0;

  virtual InvertedColumnIndexer::Ptr get_scalar_indexer(
      const std::string &field_name) const = 0;

  // caller hold segment shared_ptr for segment handle the indexer's lifetime
  virtual fts::FtsColumnIndexerPtr get_fts_indexer(
      const std::string &field_name) const = 0;

  // ---- Index queries and filters -----------------------------------------
  virtual Result<std::vector<fts::FtsResult>> fts_search(
      const std::string &field_name, const fts::FtsAstNode &ast,
      const fts::FtsQueryParams &params) = 0;

  // Returned filter is evaluated with segment-local row IDs. It translates the
  // local row ID to a global doc ID before consulting the delete store.
  // With the collection write barrier held, the current row range and deletes
  // are stable and segments with no local deletions can omit this filter.
  virtual const IndexFilter::Ptr get_filter(bool stable_rows = false) = 0;

  // ---- Persistence and lifecycle -----------------------------------------
  virtual Status flush() = 0;
  virtual Status sync_wal() = 0;

  // Both modes freeze the writer and seal FTS. kFreeze defers ordinary
  // inverted index sealing until optimize knows which inputs it can reuse.
  enum class DumpMode { kSealAll, kFreeze };
  virtual Status dump(DumpMode mode = DumpMode::kSealAll) = 0;

  // Call under collection maintenance after the writer switch has removed
  // the writing block. Finish in-place work on one frozen input and decide
  // whether to keep it. Errors and cancellation abort the attempt.
  // Merges and purges skip this step. They rebuild ordinary inverted indexes
  // from forward data, while FTS requires BitPacked source postings.
  enum class ReuseDecision { kReuse, kRebuild };
  virtual Result<ReuseDecision> prepare_for_reuse(
      std::atomic<bool> *stop_flag) = 0;

  // Full checkpoint for a writing segment; file durability only for an
  // immutable source. The caller excludes collection writes and schema edits.
  virtual Status checkpoint_for_fts(const DurableFile::Hook &hook = {}) = 0;

  struct PreparedFtsSeal {
    SegmentMeta::Ptr metadata;
    // Null after the collection has dropped its last FTS index; explicit
    // authority still requires durable switching for its remaining stores.
    FtsIndexer::Ptr indexer;
    fts::FtsFileOwner::Pointer retired_wal{};
    struct ScalarSeal {
      fts::FtsFileOwner::Pointer candidate, source;
      InvertedIndexer::Ptr reader;
      uint64_t source_bytes;
      std::string source_directory;
    };
    std::optional<ScalarSeal> scalar{};

    void preserve_files() const {
      if (indexer) {
        indexer->preserve_files();
      }
      if (scalar) {
        scalar->candidate->preserve();
      }
    }
  };

  // The collection holds write/schema exclusion across preparation, version
  // commit and publication. A failed/uncommitted candidate leaves the mutable
  // FTS source intact. Preserve its files when a commit result is uncertain.
  virtual Result<PreparedFtsSeal> prepare_fts_seal(
      const DurableFile::Hook &hook = {}) = 0;
  virtual Status migrate_fts_writer(std::atomic<bool> * = nullptr,
                                    bool * = nullptr) {
    return Status::NotSupported(
        "FTS writing migration requires a local segment");
  }
  virtual Status copy_checkpoint(const std::string &) {
    return Status::NotSupported("Snapshot requires a local segment");
  }
  // Only after a successful durable version commit; consumes prepared state.
  virtual void publish_fts_seal(PreparedFtsSeal prepared) = 0;

  // Drops the writing forward block under the exclusive segment lock. Callers
  // must use this instead of meta()->remove_writing_forward_block(): readers
  // copy that block out of the meta, so an unlocked reset can free it mid-copy.
  // Also prepares the persisted read state.
  virtual void remove_writing_forward_block() = 0;

  virtual Status destroy() = 0;

  // Caller pins this immutable segment and excludes schema changes. Legacy
  // presence is recovered from forward scan order without re-tokenization.
  virtual Result<fts::FtsFieldSource::Ptr> open_fts_source(
      const std::string &field_name,
      const std::shared_ptr<fts::FtsSpoolWorkspace> &workspace) const = 0;

  // Pure format conversion: no purge, row remapping or statistics change.
  virtual Result<PreparedFtsSeal> prepare_fts_rewrite(
      const DurableFile::Hook &hook = {},
      const std::atomic<bool> *stop_flag = nullptr) = 0;

  // Schema and generation resources are allocated before the version commit.
  // A null indexer represents dropping the final FTS field.
  virtual void publish_fts_index(CollectionSchema::Ptr schema,
                                 PreparedFtsSeal prepared) = 0;

  // Results correspond to input global IDs, including duplicates and missing
  // rows. Implementations may retain the single-row path for other layouts.
  virtual DocPtrList fetch_batch(const std::vector<uint64_t> &doc_ids,
                                 const std::optional<std::vector<std::string>>
                                     &output_fields = std::nullopt,
                                 bool include_vector = true) {
    DocPtrList docs;
    docs.reserve(doc_ids.size());
    for (auto id : doc_ids) {
      docs.push_back(fetch(id, output_fields, include_vector));
    }
    return docs;
  }

  virtual Result<DocPtrList> fetch_batch_result(
      const std::vector<uint64_t> &doc_ids,
      const std::optional<std::vector<std::string>> &output_fields =
          std::nullopt,
      bool include_vector = true) {
    DocPtrList docs;
    docs.reserve(doc_ids.size());
    for (auto id : doc_ids) {
      auto doc = fetch_doc_result(id, output_fields, include_vector);
      if (!doc.has_value()) {
        return tl::make_unexpected(doc.error());
      }
      docs.push_back(std::move(doc.value()));
    }
    return docs;
  }
};

}  // namespace zvec
