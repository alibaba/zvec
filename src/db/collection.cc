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

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>
#include <ailego/io/file_lock.h>
#include <ailego/pattern/defer.h>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/doc_iterator.h>
#include <zvec/db/options.h>
#include <zvec/db/reranker.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/collection_query_internal.h"
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/common/profiler.h"
#include "db/common/typedef.h"
#include "db/common/unpublished_artifact_guard.h"
#include "db/common/utils.h"
#include "db/common/writer_preferring_shared_mutex.h"
#include "db/doc_iterator_internal.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_merge.h"
#include "db/index/column/fts_column/fts_schema_metadata.h"
#include "db/index/column/fts_column/fts_temp_directory.h"
#include "db/index/column/fts_column/fts_writing_index.h"
#include "db/index/column/vector_column/engine_helper.hpp"
#include "db/index/common/delete_store.h"
#include "db/index/common/id_map.h"
#include "db/index/common/identifier_validation.h"
#include "db/index/common/index_filter.h"
#include "db/index/common/type_helper.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/segment/segment_manager.h"
#include "db/index/storage/wal/wal_file.h"
#include "db/sqlengine/analyzer/query_analyzer.h"
#include "db/sqlengine/sqlengine.h"
#include "zvec/core/interface/index.h"

namespace zvec {

enum class WriteMode : uint8_t {
  UNDEFINED = 0,
  INSERT,
  UPDATE,
  UPSERT,
};


Collection::~Collection() = default;

class CollectionImpl : public Collection {
  friend class Collection;
  friend Result<Collection::Ptr> internal::CreateLegacyFtsCollection(
      const std::string &, const CollectionSchema &, const CollectionOptions &);
  friend Status internal::MigrateFtsWritingCollection(Collection &);
  friend Result<Collection::Ptr> internal::OpenWithWalReplayObserver(
      const std::string &, const CollectionOptions &,
      const std::function<void(uint64_t)> &);
  friend Status internal::SnapshotFtsWritingCollection(
      Collection &, const std::string &, const DurableFile::Hook &);
  bool create_fts_runs_{false};

 public:
  explicit CollectionImpl(const std::string &path,
                          const CollectionSchema &schema);

  explicit CollectionImpl(const std::string &path);

  ~CollectionImpl() override;

 private:
  Status open(const CollectionOptions &options,
              const std::function<void(uint64_t)> &on_replayed = {});

 public:
  Status close() override;

  Status destroy() override;

  Status flush() override;
  Status sync_wal() override;

  Result<std::string> path() const override;

  Result<CollectionStats> stats() const override;

  Result<CollectionSchema> schema() const override;

  Result<CollectionOptions> options() const override;

 public:
  Status create_index(const std::string &column_name,
                      const IndexParams::Ptr &index_params,
                      const CreateIndexOptions &options) override;

  Status drop_index(const std::string &column_name) override;

  Status optimize(const OptimizeOptions &options) override;

  bool cancel_optimize() noexcept override {
    return !optimize_stop_.exchange(true, std::memory_order_relaxed);
  }

  Status add_column(const FieldSchema::Ptr &column_schema,
                    const std::string &expression,
                    const AddColumnOptions &options) override;

  Status drop_column(const std::string &column_name) override;

  Status alter_column(
      const std::string &column_name, const std::string &rename,
      const FieldSchema::Ptr &new_column_schema = nullptr,
      const AlterColumnOptions &options = AlterColumnOptions()) override;

  Result<WriteResults> insert(std::vector<Doc> &docs) override;

  Result<WriteResults> upsert(std::vector<Doc> &docs) override;

  Result<WriteResults> update(std::vector<Doc> &docs) override;

  Result<WriteResults> delete_(const std::vector<std::string> &pks) override;

  Status delete_by_filter(const std::string &filter) override;

  Result<DocPtrList> query(const SearchQuery &query) const override;

  Result<DocPtrList> query(const MultiQuery &query) const override;

  Result<InternalIdsQueryResult> query_internal_ids(
      const SearchQuery &query, bool return_scores) const override;

  Result<std::vector<std::optional<std::string>>> resolve_internal_ids(
      const std::vector<int64_t> &ids) const override;

  Result<GroupResults> group_by_query(
      const GroupByVectorQuery &query) const override;

  Result<DocPtrMap> fetch(const std::vector<std::string> &pks,
                          const std::optional<std::vector<std::string>>
                              &output_fields = std::nullopt,
                          bool include_vector = true) const override;

  Result<DocIterator::Ptr> create_iterator(
      const IteratorOptions &options = {}) override;

  Result<std::string> debug_get_hnsw_storage_mode(
      const std::string &column_name) const override;

  // Capture the docs and their schema under one shared lock on
  // schema_handle_mtx_. Reranking uses these snapshots after recall. Used by
  // the internal query_result_snapshot() free functions below. Public because
  // those free functions are not members/friends, but CollectionImpl itself is
  // not exposed in any public header, so this stays internal to this .cc.
  Result<internal::QueryResultSnapshot> query_result_snapshot_impl(
      const SearchQuery &query) const;
  Result<internal::QueryResultSnapshot> query_result_snapshot_impl(
      const MultiQuery &query) const;

 private:
  // Query bodies without locking; the caller must hold schema_handle_mtx_
  // (at least shared) for the whole duration.
  Result<DocPtrList> query_unsafe(const SearchQuery &query) const;

  Result<std::vector<DocPtrList>> collect_subquery_results(
      const MultiQuery &query, std::vector<FieldSchema::Ptr> &fields) const;

  Result<InternalIdsQueryResult> query_internal_ids_unsafe(
      const SearchQuery &query, bool return_scores,
      bool preserve_refine_order = false) const;

  Result<InternalIdsQueryResult> query_internal_ids_fallback(
      const SearchQuery &query, bool return_scores) const;

  void prepare_schema();

  Status close_internal();
  Status close_locked();
  Status close_unsafe();

  Status flush_unsafe();
  // Maintenance owns the exclusive collection file lock; temporary segment
  // and version pins are released before this guard runs, including on error.
  auto reclaim_after_maintenance() {
    return ailego::ScopeGuard::Make([this] {
      if (version_manager_) {
        version_manager_->fts_retirement()->retry();
      }
    });
  }
  Status check_write_state() const;

  Status optimize_locked(const OptimizeOptions &options, bool &publishing);

  Status create();

  Status recovery(const std::function<void(uint64_t)> &on_replayed);

  // Called only during a read-only open, after all segments have recovered.
  void prepare_query_internal_ids();

  Status create_idmap_and_delete_store();

  Status recover_idmap_and_delete_store(const Version &version);

  void reclaim_before_wal_replay(const Version &version);
  void cleanup_orphan_segment_dirs(const Version &version);

  void cleanup_unpublished_indexes(const SegmentMeta &segment);

  Status acquire_file_lock(bool create = false);

  Status init_version_manager();

  Status init_writing_segment();

  bool need_switch_to_new_segment() const;

  Status check_legacy_fts_terms(
      const std::atomic<bool> *stop_flag = nullptr) const;
  Status migrate_legacy_fts_writer(std::atomic<bool> *stop_flag = nullptr,
                                   bool *publishing = nullptr);
  bool use_fts_runs_after_schema_change(const CollectionSchema &schema) const;
  Status admit_fts_schema(const FieldSchemaPtrList &fields,
                          fts::FtsWritingSchema::Ptr *analysis) const;
  Status check_legacy_fts_index_change(const CollectionSchema &candidate,
                                       const std::string &column) const;
  Result<Segment::Ptr> create_writing_segment(uint64_t min_doc_id,
                                              bool upgrade_fts = false);

  Status switch_to_new_segment_for_writing(
      Segment::DumpMode mode = Segment::DumpMode::kSealAll,
      Segment::Ptr *prepared = nullptr, bool upgrade_fts = false,
      const std::atomic<bool> *stop_flag = nullptr);

  bool has_pending_segment_switch() const;

  Status commit_pending_segment_switch();

  Status publish_pending_segment_switch();

  Status freeze_writer_for_maintenance(
      Segment::DumpMode mode = Segment::DumpMode::kSealAll,
      Segment::Ptr *prepared = nullptr);

  Status commit_schema_change_with_new_writing_segment(
      const CollectionSchema::Ptr &new_schema,
      const Segment::Ptr &old_writing_segment, Version new_version,
      uint64_t writing_min_doc_id,
      const std::function<void()> &on_committed = nullptr,
      bool retire_old_writing_segment = true);

  static void retire_writing_segment(
      const Segment::Ptr &old_writing_segment) noexcept;

  Status commit_column_change(const CollectionSchema::Ptr &new_schema,
                              const std::function<Status(Segment *)> &change);

  Result<WriteResults> write_impl(std::vector<Doc> &docs, WriteMode mode);

  // Columns for Segment::scan: system columns (+ LOCAL_ROW_ID when vectors
  // are needed) plus the requested forward fields (all when nullopt).
  Result<std::vector<std::string>> build_iterator_columns(
      const IteratorOptions &options) const;

  // Builds the iterator state (schema snapshot, frozen segment list, cloned
  // delete store, scan columns and delete filter) into a DocIterator::Impl.
  // The caller (create_iterator) holds schema_handle_mtx_ exclusively and
  // registers the active-iterator count.
  Result<std::unique_ptr<DocIterator::Impl>> prepare_iterate(
      const IteratorOptions &options);

  //! Collects the segment list under a shared write_mtx_: writing_segment_ and
  //! the doc_ids_ behind doc_count() are mutated under the exclusive one.
  std::vector<Segment::Ptr> get_all_segments() const;

  //! Same as get_all_segments(), for callers that already hold write_mtx_.
  std::vector<Segment::Ptr> get_all_segments_unsafe() const;

  std::vector<Segment::Ptr> get_all_persist_segments() const;

  Segment::Ptr find_segment_by_doc_id(
      uint64_t doc_id, const std::vector<Segment::Ptr> &segments) const;

  SegmentID allocate_segment_id() {
    return segment_id_allocator_.fetch_add(1);
  }

  SegmentID allocate_segment_id_for_tmp_segment() {
    return tmp_segment_id_allocator_.fetch_add(1);
  }

  Result<std::vector<SegmentTask::Ptr>> prepare_compact_tasks(
      const CollectionSchema::Ptr &schema,
      const std::vector<Segment::Ptr> &segments, int concurrency,
      const IndexFilter::Ptr &filter, std::vector<SegmentID> *expired);

  Status commit_custom_optimize(
      std::vector<SegmentTask::Ptr> &tasks,
      const std::vector<SegmentID> &expired,
      const std::vector<Segment::Ptr> &opened_segments,
      UnpublishedArtifactGuard &moved_artifacts, bool &publishing);
  std::vector<SegmentTask::Ptr> build_create_vector_index_task(
      const std::vector<Segment::Ptr> &segments, const std::string &column,
      const IndexParams::Ptr &index_params, int concurrency);

  std::vector<SegmentTask::Ptr> build_create_scalar_index_task(
      const std::vector<Segment::Ptr> &segments, const std::string &column,
      const IndexParams::Ptr &index_params, int concurrency);

  std::vector<SegmentTask::Ptr> build_drop_vector_index_task(
      const std::vector<Segment::Ptr> &segments, const std::string &column);

  std::vector<SegmentTask::Ptr> build_drop_scalar_index_task(
      const std::vector<Segment::Ptr> &segments, const std::string &column);

  std::vector<SegmentTask::Ptr> build_create_fts_index_task(
      const std::vector<Segment::Ptr> &segments, const std::string &column,
      const IndexParams::Ptr &index_params, bool use_run_writer);

  std::vector<SegmentTask::Ptr> build_drop_fts_index_task(
      const std::vector<Segment::Ptr> &segments, const std::string &column);

  Status execute_tasks(std::vector<SegmentTask::Ptr> &tasks) const;

 private:
  //! Rejects while iterators are open; caller holds schema_handle_mtx_
  //! exclusively, under which the count only changes.
  Status check_no_active_iterators(const char *operation) const {
    if (active_iterators_ > 0) {
      return Status::FailedPrecondition(
          operation,
          " is not allowed while iterators are open; "
          "close all iterators first");
    }
    return Status::OK();
  }

  // Called via Impl::release_slot when an iterator is closed or destroyed.
  void decrement_active_iterators();

  Status check_wal_payload_size(const Doc &doc) const;

  Status resolve_update_doc(const Doc &doc, Doc::Ptr *out_doc,
                            uint64_t *out_doc_id) const;

  Status handle_update(Doc &doc, Segment::PublicationLock *publication);

 private:
  Status validate(const std::string &column, const FieldSchema::Ptr &schema,
                  const std::string &expression, const std::string &rename,
                  ColumnOp op);

 private:
  std::string path_;

  bool destroyed_{false};

  // Atomic because path() is the one accessor that reads it without holding
  // schema_handle_mtx_, while close() writes it under the exclusive lock.
  std::atomic<bool> closed_{false};

  CollectionSchema::Ptr schema_;

  CollectionOptions options_;

  struct QueryInternalIdsField {
    // Borrowed from schema_; the owning collection is read-only.
    const FieldSchema *schema;
    // Same order as read_only_segments_; null means no index in that segment.
    std::vector<CombinedVectorColumnIndexer::Ptr> indexers;
    // Borrowed from indexers, resolved only for immutable, unfiltered,
    // single-segment/block collections with identity document IDs.
    const VectorColumnIndexer *primary{nullptr};
    const VectorColumnIndexer *reference{nullptr};
    MetricType metric_type{MetricType::L2};
  };

  // Prepared during open and immutable until close. Queries hold
  // schema_handle_mtx_ shared; close holds it exclusively before clearing.
  std::vector<Segment::Ptr> read_only_segments_;
  std::unordered_map<std::string, QueryInternalIdsField>
      query_internal_ids_fields_;

  mutable std::shared_mutex schema_handle_mtx_;
  // Number of open iterators, guarded by schema_handle_mtx_ (exclusive).
  int active_iterators_{0};
  // Signalled when the count reaches zero; close_internal waits on it.
  std::condition_variable_any iterator_cv_;
  // Writers serialize even when preparing FTS input outside the short
  // publication critical section. Lock order: schema, batch, write, segment.
  std::mutex write_batch_mtx_;
  mutable WriterPreferringSharedMutex write_mtx_;
  // Serializes maintenance operations (optimize, schema DDL, close and
  // destroy) without holding schema_handle_mtx_, so a maintenance
  // operation waiting for a running optimize never becomes a pending
  // exclusive acquirer of the schema lock (which would block new readers).
  // Iterator creators share this lock; schema_handle_mtx_ guards snapshots.
  // Lock order: maintenance -> schema -> write -> SegmentManager; never
  // acquire maintenance_mtx_ after any of the others.
  mutable std::shared_mutex maintenance_mtx_;

  // Includes time waiting for maintenance and unwinding after cancellation.
  std::atomic<bool> optimize_in_progress_{false};

  // Only the optimize holding maintenance_mtx_ can arm this flag (false).
  // The cancelling thread and the publishing thread both disarm it (true).
  static_assert(std::atomic<bool>::is_always_lock_free);
  std::atomic<bool> optimize_stop_{true};

  // Only this handle's unpublished outputs go here. Persisted segment and block
  // IDs allocated by this handle are never reused during its lifetime.
  std::list<std::string> pending_index_unlinks_;

  std::atomic<SegmentID> segment_id_allocator_;
  std::atomic<SegmentID> tmp_segment_id_allocator_{0};

  // writing segment
  Segment::Ptr writing_segment_;
  // Uncommitted version from a segment switch whose manifest save failed.
  // Must be committed before accepting new writes, syncs, or further switches.
  // Guarded by write_mtx_ (or exclusive schema_handle_mtx_).
  std::optional<Version> pending_segment_switch_version_;
  // non-writing segments, sort by doc_id range
  SegmentManager::Ptr segment_manager_;

  // latest version: std::vector<SegmentMeta>
  VersionManager::Ptr version_manager_;

  // file lock
  ailego::File lock_file_;

  IDMap::Ptr id_map_;
  DeleteStore::Ptr delete_store_;

  sqlengine::SQLEngine::Ptr sql_engine_;
};

Result<Collection::Ptr> Collection::CreateAndOpen(
    const std::string &path, const CollectionSchema &schema,
    const CollectionOptions &options) {
  auto collection = std::make_shared<CollectionImpl>(path, schema);
  collection->create_fts_runs_ = true;

  auto s = collection->open(options);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return collection;
}

Result<Collection::Ptr> internal::CreateLegacyFtsCollection(
    const std::string &path, const CollectionSchema &schema,
    const CollectionOptions &options) {
  auto collection = std::make_shared<CollectionImpl>(path, schema);
  collection->create_fts_runs_ = false;
  auto status = collection->open(options);
  CHECK_RETURN_STATUS_EXPECTED(status);
  return collection;
}

Result<Collection::Ptr> Collection::Open(const std::string &path,
                                         const CollectionOptions &options) {
  return internal::OpenWithWalReplayObserver(path, options, {});
}

Result<Collection::Ptr> internal::OpenWithWalReplayObserver(
    const std::string &path, const CollectionOptions &options,
    const std::function<void(uint64_t)> &on_replayed) {
  auto collection = std::make_shared<CollectionImpl>(path);

  auto s = collection->open(options, on_replayed);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return collection;
}

Status internal::MigrateFtsWritingCollection(Collection &source) {
  auto *collection = dynamic_cast<CollectionImpl *>(&source);
  if (!collection) {
    return Status::NotSupported("FTS migration requires a local collection");
  }
  std::lock_guard maintenance(collection->maintenance_mtx_);
  std::lock_guard schema(collection->schema_handle_mtx_);
  std::lock_guard writer(collection->write_mtx_);
  if (collection->closed_ || collection->destroyed_ ||
      collection->options_.read_only_) {
    return Status::FailedPrecondition(
        "FTS migration requires a writable open collection");
  }
  auto status = collection->check_no_active_iterators("migrate FTS");
  CHECK_RETURN_STATUS(status);
  status = collection->check_write_state();
  CHECK_RETURN_STATUS(status);
  return collection->migrate_legacy_fts_writer();
}

bool CollectionImpl::use_fts_runs_after_schema_change(
    const CollectionSchema &schema) const {
  // A preference for sealed generations enables runs on the first FTS field.
  // Collections with an existing RocksDB writer migrate explicitly.
  return version_manager_->use_fts_runs() ||
         (!schema_->has_fts_field() && schema.has_fts_field() &&
          version_manager_->prefer_sealed_fts());
}

Status CollectionImpl::admit_fts_schema(
    const FieldSchemaPtrList &fields,
    fts::FtsWritingSchema::Ptr *analysis) const {
  auto admitted =
      fts::FtsWritingSchema::Open(fields, version_manager_->fts_write_budget());
  if (!admitted) {
    return admitted.error();
  }
  *analysis = std::move(*admitted);
  return Status::OK();
}

Status CollectionImpl::check_legacy_fts_index_change(
    const CollectionSchema &candidate, const std::string &column) const {
  const auto fields = candidate.fts_fields();
  if (version_manager_->prefer_sealed_fts() ||
      version_manager_->uses_commit_record()) {
    auto sealed = fts::format::ValidateSchemaMetadata(fields, false);
    CHECK_RETURN_STATUS(sealed);
  }

  // optimize() upgrades every legacy FTS writer, including collections that
  // still prefer RocksDB for sealed segments.
  fts::FtsWritingSchema::Ptr probe;
  auto admission = admit_fts_schema(fields, &probe);
  if (admission.ok() || !schema_->has_fts_field()) {
    return admission;
  }
  auto existing = admit_fts_schema(schema_->fts_fields(), &probe);
  if (existing.code() != StatusCode::RESOURCE_EXHAUSTED &&
      existing.code() != StatusCode::NOT_SUPPORTED) {
    return admission;
  }
  // A legacy-only configuration may already be stored on another field.
  // Keep it usable, while requiring the changed field itself to fit.
  return admit_fts_schema({candidate.get_field_ptr(column)}, &probe);
}

Status CollectionImpl::check_legacy_fts_terms(
    const std::atomic<bool> *stop_flag) const {
  // Validate every legacy dictionary before publishing the new writer. A
  // later conversion failure must not make the upgrade irreversible.
  const auto fields = schema_->fts_fields();
  for (const auto &segment : get_all_segments_unsafe()) {
    for (const auto &field : fields) {
      if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
        return Status::Cancelled();
      }
      auto column = segment->get_fts_indexer(field->name());
      if (column) {
        auto status = column->check_migration_terms(stop_flag);
        CHECK_RETURN_STATUS(status);
      }
    }
  }
  return Status::OK();
}

Status CollectionImpl::migrate_legacy_fts_writer(std::atomic<bool> *stop_flag,
                                                 bool *publishing) {
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return Status::Cancelled();
  }
  CHECK_RETURN_STATUS(check_legacy_fts_terms(stop_flag));
  fts::FtsWritingSchema::Ptr analysis;
  auto admission = admit_fts_schema(schema_->fts_fields(), &analysis);
  CHECK_RETURN_STATUS(admission);
  // The first authoritative manifest references every historical segment.
  if (!version_manager_->uses_commit_record()) {
    for (const auto &segment : get_all_persist_segments()) {
      if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
        return Status::Cancelled();
      }
      auto status = segment->checkpoint_for_fts();
      CHECK_RETURN_STATUS(status);
    }
  }
  return writing_segment_->migrate_fts_writer(stop_flag, publishing);
}

Status internal::SnapshotFtsWritingCollection(Collection &source,
                                              const std::string &destination,
                                              const DurableFile::Hook &hook) {
  auto *collection = dynamic_cast<CollectionImpl *>(&source);
  if (!collection) {
    return Status::NotSupported("FTS snapshot requires a local collection");
  }
  std::lock_guard maintenance(collection->maintenance_mtx_);
  std::lock_guard schema(collection->schema_handle_mtx_);
  std::lock_guard writer(collection->write_mtx_);
  if (collection->closed_ || collection->destroyed_ ||
      collection->options_.read_only_ ||
      !collection->version_manager_->use_fts_runs()) {
    return Status::FailedPrecondition(
        "FTS snapshot requires an open writable run-format collection");
  }
  auto status = collection->check_write_state();
  CHECK_RETURN_STATUS(status);
  const auto directory = ailego::FileHelper::PathFromUtf8(destination);
  const auto source_dir = ailego::FileHelper::PathFromUtf8(collection->path_);
  std::error_code error;
  auto parent = std::filesystem::canonical(
      directory.has_parent_path() ? directory.parent_path() : ".", error);
  // Compare existing directories by identity. This also works across drive
  // letters, through symlinks, and on case-insensitive filesystems.
  while (!error) {
    if (std::filesystem::equivalent(parent, source_dir, error)) {
      return Status::InvalidArgument(
          "Snapshot directory must be outside the source collection");
    }
    if (parent == parent.root_path()) {
      break;
    }
    parent = parent.parent_path();
  }
  if (error) {
    return Status::InvalidArgument("Cannot resolve snapshot parent: ",
                                   error.message());
  }
  status = collection->writing_segment_->checkpoint_for_fts();
  CHECK_RETURN_STATUS(status);
  if (!std::filesystem::create_directory(directory, error)) {
    return Status::InvalidArgument(
        "Snapshot requires a new destination directory");
  }
  bool complete = false;
  auto rollback = ailego::ScopeGuard::Make([&] {
    if (!complete && !FileHelper::RemoveDirectory(destination)) {
      LOG_WARN("Cannot remove incomplete snapshot directory %s",
               destination.c_str());
    }
  });
  auto version = collection->version_manager_->get_current_version();
  status = collection->id_map_->create_snapshot(FileHelper::MakeFilePath(
      destination, FileID::ID_FILE, version.id_map_path_suffix()));
  CHECK_RETURN_STATUS(status);
  auto segments = collection->get_all_persist_segments();
  segments.push_back(collection->writing_segment_);
  for (const auto &segment : segments) {
    status = segment->copy_checkpoint(destination);
    CHECK_RETURN_STATUS(status);
  }
  const auto deleted = ailego::FileHelper::PathFromUtf8(
      FileHelper::MakeFilePath(collection->path_, FileID::DELETE_FILE,
                               version.delete_snapshot_path_suffix()));
  if (std::filesystem::exists(deleted, error)) {
    std::filesystem::copy_file(deleted, directory / deleted.filename(), error);
  }
  if (error) {
    return Status::InternalError("Cannot snapshot deletion state: ",
                                 error.message());
  }
  auto lock_file = DurableFile::Replace((directory / "LOCK").u8string(), "");
  CHECK_RETURN_STATUS(lock_file.status);
  // Sync the private target before publishing its first authoritative version.
  // This includes CF checkpoint manifests, all SSTs and nested directories.
  std::vector<std::filesystem::path> directories{directory};
  std::filesystem::recursive_directory_iterator it(directory, error), end;
  for (; !error && it != end; it.increment(error)) {
    auto type = it->symlink_status(error);
    if (error) {
      break;
    }
    if (std::filesystem::is_directory(type)) {
      directories.push_back(it->path());
    } else if (std::filesystem::is_regular_file(type)) {
      status = DurableFile::SyncPath(it->path().u8string());
      CHECK_RETURN_STATUS(status);
    } else {
      return Status::InternalError("Unexpected snapshot dependency");
    }
  }
  if (error) {
    return Status::InternalError("Cannot enumerate snapshot dependencies: ",
                                 error.message());
  }
  for (auto dir = directories.rbegin(); dir != directories.rend(); ++dir) {
    status = DurableFile::SyncDirectory(dir->u8string());
    CHECK_RETURN_STATUS(status);
  }
  auto target = VersionManager::Create(destination, Version{});
  if (!target) {
    return target.error();
  }
  status = (*target)->checkpoint(version, hook);
  CHECK_RETURN_STATUS(status);
  status = DurableFile::SyncDirectory(
      directory.has_parent_path() ? directory.parent_path().u8string() : ".");
  CHECK_RETURN_STATUS(status);
  complete = true;
  return Status::OK();
}

CollectionImpl::CollectionImpl(const std::string &path,
                               const CollectionSchema &schema)
    : path_(path), schema_(std::make_shared<CollectionSchema>(schema)) {
  prepare_schema();
}

void CollectionImpl::prepare_schema() {
  // set default index params for vector fields
  for (auto &field : schema_->fields()) {
    if (field->is_vector_field()) {
      if (field->index_params() == nullptr) {
        field->set_index_params(DefaultVectorIndexParams);
      }
    }
  }
}

CollectionImpl::CollectionImpl(const std::string &path) : path_(path) {}

CollectionImpl::~CollectionImpl() {
  if (!destroyed_ && !closed_) {
    close_internal();
  }
}

Status CollectionImpl::open(const CollectionOptions &options,
                            const std::function<void(uint64_t)> &on_replayed) {
  options_ = options;

  if (schema_ != nullptr && options_.read_only_) {
    return Status::InvalidArgument(
        "Unable to create collection with read-only mode.");
  }

  Status s;
  if (schema_ == nullptr) {
    // recovery from disk
    s = recovery(on_replayed);
  } else {
    // create new collection with existing schema
    s = create();
  }

  if (!s.ok()) {
    if (version_manager_) {
      // Release partially opened segments without publishing their state.
      version_manager_->mark_requires_recovery();
    }
    return s;
  }
  if (options_.read_only_) {
    prepare_query_internal_ids();
  }

  auto profiler = std::make_shared<Profiler>();
  sql_engine_ = sqlengine::SQLEngine::create(profiler);

  return s;
}

Status CollectionImpl::close() {
  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("close"));

  return close_locked();
}

// Used only from the destructor, which cannot report errors: waiting is
// the only way to still release resources when iterators are open.
Status CollectionImpl::close_internal() {
  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::unique_lock lock(schema_handle_mtx_);

  if (active_iterators_ > 0) {
    LOG_WARN(
        "the collection is being destroyed while %d iterator(s) are "
        "open; waiting for them to close",
        active_iterators_);
    iterator_cv_.wait(lock, [&] { return active_iterators_ == 0; });
  }

  return close_locked();
}

// Requires maintenance_mtx_ and schema_handle_mtx_ (exclusive).
Status CollectionImpl::close_locked() {
  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);

  // closing twice is a no-op
  if (closed_) {
    return Status::OK();
  }
  return close_unsafe();
}

Status CollectionImpl::close_unsafe() {
  closed_ = true;
  Status result = Status::OK();

  // flush
  if (!options_.read_only_) {
    auto s = flush_unsafe();
    if (!s.ok()) {
      result = s;
    }
  }

  query_internal_ids_fields_.clear();
  read_only_segments_.clear();

  // always release resources regardless of flush outcome
  writing_segment_.reset();
  segment_manager_.reset();
  auto retirement = version_manager_ && !options_.read_only_
                        ? version_manager_->fts_retirement()
                        : nullptr;
  version_manager_.reset();
  id_map_.reset();
  delete_store_.reset();

  // Drain last releases from segment handles before dropping the file lock.
  if (retirement) {
    retirement->retry();
  }
  lock_file_.close();

  return result;
}

Status CollectionImpl::destroy() {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("destroy"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

  auto s = close_unsafe();
  CHECK_RETURN_STATUS(s);

  ailego::FileHelper::RemoveDirectory(path_.c_str());

  destroyed_ = true;

  return Status::OK();
}

Status CollectionImpl::flush() {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  // The exclusive schema lock also excludes all readers while the writing
  // segment's flush() (which takes the segment lock itself) migrates its
  // memory components into persisted stores.
  std::lock_guard lock(schema_handle_mtx_);
  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

  return flush_unsafe();
}

Status CollectionImpl::check_write_state() const {
  if (version_manager_ && version_manager_->requires_recovery()) {
    return Status::FailedPrecondition(
        "Uncertain database write or manifest commit; reopen required");
  }
  return Status::OK();
}

Status CollectionImpl::sync_wal() {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;
  std::shared_lock schema_lock(schema_handle_mtx_);
  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  Segment::Ptr segment;
  bool has_pending_switch = false;
  {
    std::shared_lock write_lock(write_mtx_);
    has_pending_switch = has_pending_segment_switch();
    segment = writing_segment_;
  }
  if (has_pending_switch) {
    std::lock_guard write_lock(write_mtx_);
    auto s = publish_pending_segment_switch();
    CHECK_RETURN_STATUS(s);
    segment = writing_segment_;
  }
  if (!segment) {
    return Status::InternalError("Cannot sync WAL without a writing segment");
  }
  return segment->sync_wal();
}

Status CollectionImpl::flush_unsafe() {
  CHECK_RETURN_STATUS(check_write_state());
  if (!writing_segment_) {
    return Status::InternalError(
        "flush writing segment failed because writing segment is nullptr");
  }
  auto s = publish_pending_segment_switch();
  CHECK_RETURN_STATUS(s);
  auto status = writing_segment_->flush();
  version_manager_->fts_retirement()->retry();
  return status;
}

Result<std::string> CollectionImpl::path() const {
  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  return path_;
}

Result<CollectionStats> CollectionImpl::stats() const {
  std::shared_lock<std::shared_mutex> lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  // Shared write_mtx_ before reading the segment list: get_all_segments()
  // reads writing_segment_ and doc_count() below iterates doc_ids_, both
  // of which Insert mutates under the exclusive write_mtx_.
  std::shared_lock write_lock(write_mtx_);
  CHECK_RETURN_STATUS_EXPECTED(check_write_state());

  auto segments = get_all_segments_unsafe();

  CollectionStats stats;
  auto vector_fields = schema_->vector_fields();
  if (segments.empty()) {
    stats.doc_count = 0;
    for (auto &field : vector_fields) {
      stats.index_completeness[field->name()] =
          1;  // if no doc, completeness is 1
    }
    return stats;
  }

  auto filter = delete_store_->make_filter();
  std::vector<uint64_t> live(segments.size());
  for (size_t i = 0; i < segments.size(); ++i) {
    live[i] = segments[i]->doc_count(filter);
    stats.doc_count += live[i];
  }

  for (auto &field : vector_fields) {
    if (stats.doc_count == 0) {
      stats.index_completeness[field->name()] = 1;
      continue;
    }

    uint64_t indexed_doc_count{0};
    for (size_t i = 0; i < segments.size(); ++i) {
      if (segments[i]->meta()->vector_indexed(field->name())) {
        indexed_doc_count += live[i];
      }
    }
    stats.index_completeness[field->name()] =
        indexed_doc_count * 1.0 / stats.doc_count;
  }

  return stats;
}

Result<CollectionSchema> CollectionImpl::schema() const {
  std::shared_lock<std::shared_mutex> lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  return *schema_;
}

Result<CollectionOptions> CollectionImpl::options() const {
  std::shared_lock<std::shared_mutex> lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  return options_;
}

Status CollectionImpl::create_index(const std::string &column_name,
                                    const IndexParams::Ptr &index_params,
                                    const CreateIndexOptions &options) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);
  auto reclaim = reclaim_after_maintenance();

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("create_index"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  CHECK_RETURN_STATUS(check_write_state());

  if (index_params == nullptr) {
    return Status::InvalidArgument("create_index: index_params is null");
  }

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  auto s = new_schema->add_index(column_name, index_params);
  CHECK_RETURN_STATUS(s);
  s = new_schema->validate();
  CHECK_RETURN_STATUS(s);

  auto field = schema_->get_field(column_name);
  if (field->index_params() != nullptr &&
      *field->index_params() == *index_params) {
    // equal index params
    return Status::OK();
  }

  // Reject creating a non-vector index when the column already has a different
  // non-vector index type (e.g. adding FTS when INVERT exists, or vice versa).
  if (!field->is_vector_field() && field->index_params() != nullptr &&
      field->index_params()->type() != index_params->type()) {
    return Status::NotSupported(
        "create_index: column[", column_name, "] already has index type [",
        IndexTypeCodeBook::AsString(field->index_params()->type()),
        "], cannot create index type [",
        IndexTypeCodeBook::AsString(index_params->type()),
        "] on the same column");
  }

  const bool use_run_writer = index_params->type() == IndexType::FTS &&
                              use_fts_runs_after_schema_change(*new_schema);
  fts::FtsWritingSchema::Ptr analysis, rebuilt_field;
  if (use_run_writer) {
    // Admit both the successor writer and any run builder for historical rows
    // before rolling over the current segment.
    s = admit_fts_schema(new_schema->fts_fields(), &analysis);
    CHECK_RETURN_STATUS(s);
    if (writing_segment_->has_record() || segment_manager_->segment_count()) {
      s = admit_fts_schema({new_schema->get_field_ptr(column_name)},
                           &rebuilt_field);
      CHECK_RETURN_STATUS(s);
    }
  } else if (index_params->type() == IndexType::FTS) {
    s = check_legacy_fts_index_change(*new_schema, column_name);
    CHECK_RETURN_STATUS(s);
  }

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  s = freeze_writer_for_maintenance();
  CHECK_RETURN_STATUS(s);

  auto old_writing_segment = writing_segment_;
  Version new_version = version_manager_->get_current_version();
  auto writing_min_doc_id = old_writing_segment->meta()->min_doc_id();

  // DDL tasks only run on persisted segments. Non-empty writing segment has
  // already been switched to a persisted segment above.
  auto persist_segments = get_all_persist_segments();

  bool is_vector_field = field->is_vector_field();

  std::vector<SegmentTask::Ptr> tasks;
  if (is_vector_field) {
    tasks = build_create_vector_index_task(persist_segments, column_name,
                                           index_params, options.concurrency_);
  } else if (index_params->type() == IndexType::INVERT) {
    tasks = build_create_scalar_index_task(persist_segments, column_name,
                                           index_params, options.concurrency_);
  } else if (index_params->type() == IndexType::FTS) {
    tasks = build_create_fts_index_task(persist_segments, column_name,
                                        index_params, use_run_writer);
  } else {
    return Status::NotSupported(
        "create_index: index type [",
        IndexTypeCodeBook::AsString(index_params->type()),
        "] is not supported");
  }

  if (!tasks.empty()) {
    s = execute_tasks(tasks);
    CHECK_RETURN_STATUS(s);
  }

  new_version.set_schema(*new_schema);

  for (auto &task : tasks) {
    auto &task_info = task->task_info();

    if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
      auto create_index_task = std::get<CreateVectorIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          create_index_task.output_segment_meta_);
    } else if (std::holds_alternative<CreateScalarIndexTask>(task_info)) {
      auto create_index_task = std::get<CreateScalarIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          create_index_task.output_segment_meta_);
    } else if (std::holds_alternative<CreateFtsIndexTask>(task_info)) {
      auto &fts_task = std::get<CreateFtsIndexTask>(task_info);
      fts_task.output_schema_ = std::make_shared<CollectionSchema>(*new_schema);
      s = new_version.update_persisted_segment_meta(
          fts_task.output_segment_meta_);
    }
    CHECK_RETURN_STATUS(s);
  }

  auto preserve_or_disarm_tasks = [&]() {
    for (auto &task : tasks) {
      task->disarm_unpublished_artifacts();
      if (const auto *vector =
              std::get_if<CreateVectorIndexTask>(&task->task_info())) {
        vector->preserve_files();
      } else if (const auto *scalar =
                     std::get_if<CreateScalarIndexTask>(&task->task_info())) {
        if (scalar->candidate_) {
          scalar->candidate_->preserve();
        }
      }
    }
  };
  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, std::move(new_version),
      writing_min_doc_id, preserve_or_disarm_tasks);
  if (!s.ok() && version_manager_->requires_recovery()) {
    preserve_or_disarm_tasks();
    for (const auto &task : tasks) {
      if (const auto *fts =
              std::get_if<CreateFtsIndexTask>(&task->task_info())) {
        if (fts->output_fts_indexer_) {
          fts->output_fts_indexer_->preserve_files();
        }
      }
    }
  }
  CHECK_RETURN_STATUS(s);

  // 4. remove old segments or block
  for (auto &task : tasks) {
    auto &task_info = task->task_info();
    if (version_manager_->uses_commit_record() &&
        !std::holds_alternative<CreateFtsIndexTask>(task_info)) {
      // Durable publication installed a preopened read-only replacement.
      continue;
    }

    if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
      auto create_index_task = std::get<CreateVectorIndexTask>(task_info);
      s = create_index_task.input_segment_->reload_vector_index(
          *new_schema, create_index_task.output_segment_meta_,
          create_index_task.output_vector_indexers_,
          create_index_task.output_quant_vector_indexers_);
    } else if (std::holds_alternative<CreateScalarIndexTask>(task_info)) {
      auto create_index_task = std::get<CreateScalarIndexTask>(task_info);
      s = create_index_task.input_segment_->reload_scalar_index(
          *new_schema, create_index_task.output_segment_meta_,
          create_index_task.output_scalar_indexer_);
    } else if (std::holds_alternative<CreateFtsIndexTask>(task_info)) {
      auto &fts_task = std::get<CreateFtsIndexTask>(task_info);
      fts_task.input_segment_->publish_fts_index(
          std::move(fts_task.output_schema_),
          {fts_task.output_segment_meta_, fts_task.output_fts_indexer_});
      s = Status::OK();
    }
    if (!s.ok() && version_manager_->uses_commit_record()) {
      // The new schema and preopened readers are already authoritative.
      // Cleanup failure must not report this committed DDL as rolled back.
      LOG_WARN("Committed index change; old index cleanup failed: %s",
               s.message().c_str());
    } else {
      CHECK_RETURN_STATUS(s);
    }
  }

  return Status::OK();
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_create_vector_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column,
    const IndexParams::Ptr &index_params, int concurrency) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    if (!segment->vector_index_ready(column, index_params)) {
      tasks.push_back(SegmentTask::CreateCreateVectorIndexTask(
          CreateVectorIndexTask{segment, column, index_params, concurrency,
                                version_manager_->fts_retirement(),
                                version_manager_->uses_commit_record()}));
    }
  }
  return tasks;
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_create_scalar_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column,
    const IndexParams::Ptr &index_params, int concurrency) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.push_back(SegmentTask::CreateCreateScalarIndexTask(
        CreateScalarIndexTask{segment,
                              {column},
                              index_params,
                              concurrency,
                              version_manager_->uses_commit_record()}));
  }
  return tasks;
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_create_fts_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column,
    const IndexParams::Ptr &index_params, bool use_run_writer) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.push_back(SegmentTask::CreateCreateFtsIndexTask(
        CreateFtsIndexTask{segment, column, index_params, use_run_writer}));
  }
  return tasks;
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_drop_fts_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.push_back(
        SegmentTask::CreateDropFtsIndexTask(DropFtsIndexTask{segment, column}));
  }
  return tasks;
}

Status CollectionImpl::execute_tasks(
    std::vector<SegmentTask::Ptr> &tasks) const {
  Status s;
  for (auto &task : tasks) {
    s = SegmentHelper::Execute(task);
    if (!s.ok()) {
      return s;
    }
  }

  return Status::OK();
}

Status CollectionImpl::drop_index(const std::string &column_name) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);
  auto reclaim = reclaim_after_maintenance();

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("drop_index"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  CHECK_RETURN_STATUS(check_write_state());

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  auto s = new_schema->drop_index(column_name);
  CHECK_RETURN_STATUS(s);

  auto field = schema_->get_field(column_name);
  if (field->index_params() == nullptr) {
    return Status::OK();  // return ok if not indexed
  }

  if (field->is_vector_field() &&
      *field->index_params() == DefaultVectorIndexParams) {
    return Status::OK();
  }

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  s = freeze_writer_for_maintenance();
  CHECK_RETURN_STATUS(s);

  auto old_writing_segment = writing_segment_;
  Version new_version = version_manager_->get_current_version();
  auto writing_min_doc_id = old_writing_segment->meta()->min_doc_id();

  auto persist_segments = get_all_persist_segments();

  bool is_vector_field = field->is_vector_field();

  std::vector<SegmentTask::Ptr> tasks;
  if (is_vector_field) {
    tasks = build_drop_vector_index_task(persist_segments, column_name);
  } else if (field->index_params()->type() == IndexType::INVERT) {
    tasks = build_drop_scalar_index_task(persist_segments, column_name);
  } else if (field->index_params()->type() == IndexType::FTS) {
    tasks = build_drop_fts_index_task(persist_segments, column_name);
  } else {
    return Status::NotSupported(
        "drop_index: index type [",
        IndexTypeCodeBook::AsString(field->index_params()->type()),
        "] on column[", column_name, "] is not supported");
  }

  if (!tasks.empty()) {
    s = execute_tasks(tasks);
    CHECK_RETURN_STATUS(s);
  }

  new_version.set_schema(*new_schema);

  for (auto &task : tasks) {
    auto &task_info = task->task_info();

    if (std::holds_alternative<DropVectorIndexTask>(task_info)) {
      auto drop_index_task = std::get<DropVectorIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          drop_index_task.output_segment_meta_);
    } else if (std::holds_alternative<DropScalarIndexTask>(task_info)) {
      auto drop_index_task = std::get<DropScalarIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          drop_index_task.output_segment_meta_);
    } else if (std::holds_alternative<DropFtsIndexTask>(task_info)) {
      auto &fts_task = std::get<DropFtsIndexTask>(task_info);
      fts_task.output_schema_ = std::make_shared<CollectionSchema>(*new_schema);
      s = new_version.update_persisted_segment_meta(
          fts_task.output_segment_meta_);
    }
    CHECK_RETURN_STATUS(s);
  }

  auto preserve_or_disarm_tasks = [&]() {
    for (auto &task : tasks) {
      task->disarm_unpublished_artifacts();
      const auto &info = task->task_info();
      const auto *vector = std::get_if<DropVectorIndexTask>(&info);
      const auto *scalar = std::get_if<DropScalarIndexTask>(&info);
      if (vector && vector->candidate_) {
        vector->candidate_->preserve();
      }
      if (scalar && scalar->candidate_) {
        scalar->candidate_->preserve();
      }
    }
  };
  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, std::move(new_version),
      writing_min_doc_id, preserve_or_disarm_tasks);
  if (!s.ok() && version_manager_->requires_recovery()) {
    preserve_or_disarm_tasks();
    for (const auto &task : tasks) {
      if (const auto *fts = std::get_if<DropFtsIndexTask>(&task->task_info())) {
        if (fts->output_fts_indexer_) {
          fts->output_fts_indexer_->preserve_files();
        }
      }
    }
  }
  CHECK_RETURN_STATUS(s);

  // 4. remove old segments or block
  for (auto &task : tasks) {
    auto &task_info = task->task_info();
    if (version_manager_->uses_commit_record() &&
        !std::holds_alternative<DropFtsIndexTask>(task_info)) {
      // Durable publication installed a preopened read-only replacement.
      continue;
    }

    if (std::holds_alternative<DropVectorIndexTask>(task_info)) {
      auto drop_index_task = std::get<DropVectorIndexTask>(task_info);
      s = drop_index_task.input_segment_->reload_vector_index(
          *new_schema, drop_index_task.output_segment_meta_,
          drop_index_task.output_vector_indexers_);
    } else if (std::holds_alternative<DropScalarIndexTask>(task_info)) {
      auto drop_index_task = std::get<DropScalarIndexTask>(task_info);
      s = drop_index_task.input_segment_->reload_scalar_index(
          *new_schema, drop_index_task.output_segment_meta_,
          drop_index_task.output_scalar_indexer_);
    } else if (std::holds_alternative<DropFtsIndexTask>(task_info)) {
      auto &fts_task = std::get<DropFtsIndexTask>(task_info);
      fts_task.input_segment_->publish_fts_index(
          std::move(fts_task.output_schema_),
          {fts_task.output_segment_meta_, fts_task.output_fts_indexer_});
      s = Status::OK();
    }
    if (!s.ok() && version_manager_->uses_commit_record()) {
      // The new schema and preopened readers are already authoritative.
      // Cleanup failure must not report this committed DDL as rolled back.
      LOG_WARN("Committed index change; old index cleanup failed: %s",
               s.message().c_str());
    } else {
      CHECK_RETURN_STATUS(s);
    }
  }

  return Status::OK();
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_drop_vector_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.emplace_back(
        SegmentTask::CreateDropVectorIndexTask(DropVectorIndexTask{
            segment, column, version_manager_->uses_commit_record(),
            version_manager_->fts_retirement()}));
  }
  return tasks;
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_drop_scalar_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.emplace_back(
        SegmentTask::CreateDropScalarIndexTask(DropScalarIndexTask(
            segment, {column}, version_manager_->uses_commit_record())));
  }
  return tasks;
}

Status CollectionImpl::optimize(const OptimizeOptions &options) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  // Reject duplicates before queuing behind DDL or another maintenance call.
  if (optimize_in_progress_.exchange(true, std::memory_order_relaxed)) {
    return Status::FailedPrecondition(
        "optimize is already in progress on this collection");
  }
  AILEGO_DEFER(
      [&]() { optimize_in_progress_.store(false, std::memory_order_relaxed); });

  // Serialize against other maintenance operations for the whole optimize.
  std::lock_guard maintenance_lock(maintenance_mtx_);
  auto reclaim = reclaim_after_maintenance();

  bool publishing = false;
  optimize_stop_.store(false, std::memory_order_relaxed);
  AILEGO_DEFER(
      [&]() { optimize_stop_.store(true, std::memory_order_relaxed); });
  auto result = optimize_locked(options, publishing);
  // A closed/destroyed collection or an uncertain commit freezes the handle
  // until reopen; never dereference a cleared version_manager_ or mask the
  // error as a safe cancellation.
  if (!version_manager_ || version_manager_->requires_recovery()) {
    return result;
  }
  // An accepted request also wins if a builder reports an ordinary error
  // while unwinding, or if there was no work to commit.
  if (optimize_stop_.exchange(true, std::memory_order_relaxed) && !publishing) {
    return Status::Cancelled();
  }
  return result;
}

Status CollectionImpl::optimize_locked(const OptimizeOptions &options,
                                       bool &publishing) {
  std::vector<Segment::Ptr> persist_segments;
  IndexFilter::Ptr compact_filter;

  // Phase 1: prepare a replacement, then checkpoint and switch writers.
  {
    Segment::Ptr prepared;
    AILEGO_DEFER([&]() { retire_writing_segment(prepared); });
    std::unique_lock schema_lock(schema_handle_mtx_);
    CHECK_RETURN_STATUS(check_no_active_iterators("optimize"));
    CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
    CHECK_CLOSED_RETURN_STATUS(closed_, false);
    CHECK_RETURN_STATUS(check_write_state());

    if (optimize_stop_.load(std::memory_order_relaxed)) {
      return Status::Cancelled();
    }
    const bool upgrade =
        schema_->has_fts_field() && !version_manager_->use_fts_runs();

    // maintenance_mtx_ pins the schema and excludes close and new iterators.
    // Inserts may roll the writer while RocksDB opens. Bind the document
    // range to the actual writer only after reacquiring the lock.
    if (writing_segment_->doc_count() > 0) {
      schema_lock.unlock();
      auto result = create_writing_segment(0, upgrade);
      if (!result) {
        return result.error();
      }
      prepared = std::move(result.value());
      schema_lock.lock();
    }

    std::lock_guard write_lock(write_mtx_);
    if (optimize_stop_.load(std::memory_order_relaxed)) {
      return Status::Cancelled();
    }
    CHECK_RETURN_STATUS(check_write_state());
    if (upgrade) {
      auto s = publish_pending_segment_switch();
      CHECK_RETURN_STATUS(s);
      if (writing_segment_->doc_count() > 0) {
        // Seal the legacy index directly and publish the new run writer in
        // the same manifest. There is no intermediate run to import and copy.
        s = switch_to_new_segment_for_writing(Segment::DumpMode::kFreeze,
                                              &prepared, true, &optimize_stop_);
      } else {
        bool *final_publish =
            get_all_persist_segments().empty() ? &publishing : nullptr;
        s = migrate_legacy_fts_writer(&optimize_stop_, final_publish);
      }
      CHECK_RETURN_STATUS(s);
    } else {
      auto s =
          freeze_writer_for_maintenance(Segment::DumpMode::kFreeze, &prepared);
      CHECK_RETURN_STATUS(s);
    }

    persist_segments = get_all_persist_segments();
    // A later upsert may exist only in the new writer's unsynced WAL.
    // Never purge its checkpointed predecessor during this compaction.
    if (!persist_segments.empty() && !delete_store_->empty()) {
      compact_filter = delete_store_->clone()->make_filter();
    }
    if (persist_segments.empty() && schema_->has_fts_field() &&
        !version_manager_->prefer_sealed_fts()) {
      if (optimize_stop_.exchange(true, std::memory_order_relaxed)) {
        return Status::Cancelled();
      }
      publishing = true;
      auto candidate = version_manager_->get_current_version();
      candidate.set_prefer_sealed_fts(true);
      auto s = version_manager_->checkpoint(candidate);
      CHECK_RETURN_STATUS(s);
    }
  }

  // Phase 2: lock-free optimize. Readers and writers proceed freely.
  for (auto it = pending_index_unlinks_.begin();
       it != pending_index_unlinks_.end();) {
    if (!publishing && optimize_stop_.load(std::memory_order_relaxed))
      return Status::Cancelled();
    const auto ec = FileHelper::RemoveUnpublishedIndex(
        ailego::FileHelper::PathFromUtf8(*it));
    if (ec) {
      LOG_WARN("Failed to retry unpublished index removal %s: %s", it->c_str(),
               ec.message().c_str());
      ++it;
    } else {
      it = pending_index_unlinks_.erase(it);
    }
  }
  if (persist_segments.empty()) return Status::OK();

  std::vector<SegmentID> expired;
  auto plan =
      prepare_compact_tasks(schema_, persist_segments, options.concurrency_,
                            compact_filter, &expired);
  if (!plan.has_value()) {
    return plan.error();
  }
  auto &tasks = plan.value();
  // Bind custom containers to their final segment identity before writing
  // bytes; moving a private directory must not change that persisted identity.
  for (auto &task : tasks) {
    if (auto *compact = std::get_if<CompactTask>(&task->task_info())) {
      compact->published_segment_id_ = allocate_segment_id();
    }
  }
  if (optimize_stop_.load(std::memory_order_relaxed)) {
    return Status::Cancelled();
  }
  Status s;
  for (auto &task : tasks) {
    if (std::holds_alternative<CreateVectorIndexTask>(task->task_info())) {
      task->unpublished_artifacts().set_pending_index_unlinks(
          &pending_index_unlinks_);
    }
    s = SegmentHelper::Execute(task, &optimize_stop_);
    CHECK_RETURN_STATUS(s);
  }

  // End of phase 2 (still lock-free): move built tmp segments to their
  // final paths and open them before the manifest is persisted, so a
  // failure aborts cleanly without a version/disk mismatch.
  // Declare moved_artifacts before opened_segments so open handles close
  // before any cleanup removes the moved directories.
  UnpublishedArtifactGuard moved_artifacts;
  std::vector<Segment::Ptr> opened_segments;
  for (auto &task : tasks) {
    if (optimize_stop_.load(std::memory_order_relaxed)) {
      return Status::Cancelled();
    }
    auto &task_info = task->task_info();
    if (!std::holds_alternative<CompactTask>(task_info)) {
      continue;
    }
    auto &compact_task = std::get<CompactTask>(task_info);
    if (!compact_task.output_segment_meta_) {
      continue;
    }

    auto tmp_segment_path =
        FileHelper::MakeTempSegmentPath(path_, compact_task.output_segment_id_);
    auto new_segment_id = compact_task.published_segment_id_.value();
    auto new_segment_path = FileHelper::MakeSegmentPath(path_, new_segment_id);

    auto pending_moved_dir =
        UnpublishedArtifactGuard::prepare_directory(new_segment_path);
    if (FileHelper::FileExists(new_segment_path) ||
        !FileHelper::MoveDirectory(tmp_segment_path, new_segment_path)) {
      return Status::InternalError("move segment directory failed");
    }
    compact_task.owns_temp_directory_ = false;
    task->disarm_unpublished_artifacts();
    moved_artifacts.arm(pending_moved_dir);
    compact_task.output_segment_meta_->set_id(new_segment_id);

    auto new_segment =
        Segment::Open(path_, *schema_, *compact_task.output_segment_meta_,
                      id_map_, delete_store_, version_manager_,
                      SegmentOptions{true, options_.enable_mmap_});
    if (!new_segment.has_value()) {
      return new_segment.error();
    }
    s = new_segment.value()->check_compaction_doc_ids();
    CHECK_RETURN_STATUS(s);
    opened_segments.push_back(new_segment.value());
  }

  // Phase 3: short exclusive commit. No readers can be using the old
  // indexers — they all hold the shared schema lock — so in-place
  // reload_vector_index() is safe.
  {
    // No iterator wait: phase 1 rejects open iterators and create_iterator
    // is rejected while optimize holds maintenance_mtx_, so the count is
    // zero here.
    std::unique_lock schema_lock(schema_handle_mtx_);
    std::lock_guard write_lock(write_mtx_);

    s = publish_pending_segment_switch();
    CHECK_RETURN_STATUS(s);

    bool custom_commit =
        version_manager_->uses_commit_record() || schema_->has_fts_field();
    for (const auto &task : tasks) {
      custom_commit = custom_commit || task->requires_commit_record();
    }
    if (custom_commit) {
      return commit_custom_optimize(tasks, expired, opened_segments,
                                    moved_artifacts, publishing);
    }

    Version new_version = version_manager_->get_current_version();

    for (auto id : expired) {
      s = new_version.remove_persisted_segment_meta(id);
      CHECK_RETURN_STATUS(s);
    }
    for (auto &task : tasks) {
      auto task_info = task->task_info();

      if (std::holds_alternative<CompactTask>(task_info)) {
        auto compact_task = std::get<CompactTask>(task_info);

        if (compact_task.output_segment_meta_) {
          s = new_version.add_persisted_segment_meta(
              compact_task.output_segment_meta_);
          CHECK_RETURN_STATUS(s);
          new_version.set_next_segment_id(segment_id_allocator_.load());
        }

        for (auto input_segment : compact_task.input_segments_) {
          s = new_version.remove_persisted_segment_meta(input_segment->id());
          CHECK_RETURN_STATUS(s);
        }
      } else if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
        auto create_index_task = std::get<CreateVectorIndexTask>(task_info);
        s = new_version.update_persisted_segment_meta(
            create_index_task.output_segment_meta_);
        CHECK_RETURN_STATUS(s);
      }
    }

    // This exchange decides the race with cancel_optimize(). From here on,
    // completing publication is the only way to keep memory and disk in sync.
    if (optimize_stop_.exchange(true, std::memory_order_relaxed)) {
      return Status::Cancelled();
    }
    publishing = true;
    s = version_manager_->checkpoint(new_version);
    if (s.ok() || version_manager_->requires_recovery()) {
      // Disarm all new artifacts immediately after manifest persistence or
      // uncertain commit so recovery never loses referenced files.
      moved_artifacts.disarm();
      for (auto &task : tasks) {
        task->disarm_unpublished_artifacts();
        if (const auto *vector =
                std::get_if<CreateVectorIndexTask>(&task->task_info())) {
          vector->preserve_files();
        }
      }
    }
    CHECK_RETURN_STATUS(s);

    // publish new segments, retire compacted inputs and reload rebuilt
    // vector indexes
    for (auto id : expired) {
      s = segment_manager_->destroy_segment(id);
      CHECK_RETURN_STATUS(s);
    }
    size_t opened_index = 0;
    for (auto &task : tasks) {
      auto task_info = task->task_info();

      if (std::holds_alternative<CompactTask>(task_info)) {
        auto compact_task = std::get<CompactTask>(task_info);

        if (compact_task.output_segment_meta_) {
          if (opened_index >= opened_segments.size()) {
            return Status::InternalError("opened_segments index out of bounds");
          }
          s = segment_manager_->add_segment(opened_segments[opened_index++]);
          CHECK_RETURN_STATUS(s);
        }

        for (auto input_segment : compact_task.input_segments_) {
          s = segment_manager_->destroy_segment(input_segment->id());
          CHECK_RETURN_STATUS(s);
        }
      } else if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
        auto create_index_task = std::get<CreateVectorIndexTask>(task_info);

        s = create_index_task.input_segment_->reload_vector_index(
            *schema_, create_index_task.output_segment_meta_,
            create_index_task.output_vector_indexers_,
            create_index_task.output_quant_vector_indexers_);
        CHECK_RETURN_STATUS(s);
      }
    }
  }

  // Drop the final references outside the publish locks. Retired segments
  // close their inverted indexes and remove their directories here.
  tasks.clear();
  persist_segments.clear();

  return Status::OK();
}

Status CollectionImpl::commit_custom_optimize(
    std::vector<SegmentTask::Ptr> &tasks, const std::vector<SegmentID> &expired,
    const std::vector<Segment::Ptr> &opened_segments,
    UnpublishedArtifactGuard &moved_artifacts, bool &publishing) {
  // The caller holds schema/write exclusion. Capture the latest writer and
  // deletion checkpoint after the concurrent build phase, then prepare all
  // immutable replacements before changing the authoritative version.
  auto status = writing_segment_->checkpoint_for_fts();
  CHECK_RETURN_STATUS(status);
  for (const auto &source : segment_manager_->get_segments()) {
    status = source->checkpoint_for_fts();
    CHECK_RETURN_STATUS(status);
  }
  auto candidate = version_manager_->get_current_version();
  if (schema_->has_fts_field()) {
    candidate.set_prefer_sealed_fts(true);
  }
  std::vector<Segment::Ptr> additions = opened_segments;
  std::vector<SegmentID> removals = expired;
  for (auto id : expired) {
    status = candidate.remove_persisted_segment_meta(id);
    CHECK_RETURN_STATUS(status);
  }
  std::map<SegmentID, SegmentMeta::Ptr> changed;
  for (const auto &task : tasks) {
    const auto &info = task->task_info();
    if (const auto *compact = std::get_if<CompactTask>(&info)) {
      if (compact->output_segment_meta_) {
        status =
            candidate.add_persisted_segment_meta(compact->output_segment_meta_);
        CHECK_RETURN_STATUS(status);
      }
      for (const auto &input : compact->input_segments_) {
        removals.push_back(input->id());
        status = candidate.remove_persisted_segment_meta(input->id());
        CHECK_RETURN_STATUS(status);
      }
    } else if (const auto *vector = std::get_if<CreateVectorIndexTask>(&info)) {
      changed[vector->input_segment_->id()] =
          std::make_shared<SegmentMeta>(*vector->output_segment_meta_);
    }
  }
  // A single segment may have independent vector and FTS rewrite tasks.
  // Combine only the rewritten FTS block into an already prepared vector meta.
  for (const auto &task : tasks) {
    if (const auto *rewrite = std::get_if<RewriteFtsTask>(&task->task_info())) {
      if (!rewrite->prepared_) {
        return Status::InternalError("Missing prepared FTS rewrite");
      }
      auto &meta = changed[rewrite->input_segment_->id()];
      if (!meta) {
        meta = std::make_shared<SegmentMeta>(*rewrite->prepared_->metadata);
      } else {
        meta->remove_fts_index_block();
        for (const auto &block :
             rewrite->prepared_->metadata->persisted_blocks()) {
          if (block.type() == BlockType::FTS_INDEX) {
            meta->add_persisted_block(block);
          }
        }
      }
    }
  }
  for (const auto &entry : changed) {
    status = candidate.update_persisted_segment_meta(entry.second);
    CHECK_RETURN_STATUS(status);
    auto opened = Segment::Open(path_, *schema_, *entry.second, id_map_,
                                delete_store_, version_manager_,
                                SegmentOptions{true, options_.enable_mmap_});
    if (!opened) {
      return opened.error();
    }
    additions.push_back(std::move(*opened));
  }
  for (const auto &segment : additions) {
    status = segment->checkpoint_for_fts();
    CHECK_RETURN_STATUS(status);
  }
  auto publication = segment_manager_->prepare_update(additions, removals);
  if (!publication) {
    return publication.error();
  }
  candidate.set_next_segment_id(segment_id_allocator_.load());
  if (optimize_stop_.exchange(true, std::memory_order_relaxed)) {
    return Status::Cancelled();
  }
  publishing = true;
  status = version_manager_->checkpoint(candidate);
  if (status.ok() || version_manager_->requires_recovery()) {
    moved_artifacts.disarm();
    for (auto &task : tasks) {
      task->disarm_unpublished_artifacts();
      if (const auto *vector =
              std::get_if<CreateVectorIndexTask>(&task->task_info())) {
        vector->preserve_files();
      }
    }
  }
  if (!status.ok()) {
    if (version_manager_->requires_recovery()) {
      for (const auto &task : tasks) {
        if (const auto *rewrite =
                std::get_if<RewriteFtsTask>(&task->task_info())) {
          rewrite->prepared_->indexer->preserve_files();
        }
      }
    }
    return status;
  }
  for (auto &task : tasks) {
    if (auto *rewrite = std::get_if<RewriteFtsTask>(&task->task_info())) {
      rewrite->input_segment_->publish_fts_seal(std::move(*rewrite->prepared_));
    }
  }
  segment_manager_->publish_update(std::move(*publication));
  return Status::OK();
}

Result<std::vector<SegmentTask::Ptr>> CollectionImpl::prepare_compact_tasks(
    const CollectionSchema::Ptr &schema,
    const std::vector<Segment::Ptr> &segments, int concurrency,
    const IndexFilter::Ptr &filter, std::vector<SegmentID> *expired) {
  std::vector<SegmentTask::Ptr> tasks;

  bool custom_fts = schema->has_fts_field();
  const auto is_legacy_fts = [](const BlockMeta &block) {
    return block.type() == BlockType::FTS_INDEX && !block.fts_base_;
  };
  // Fully deleted segments can be retired without copying any data. Exclude
  // them from the purge ratio and reuse the live counts for grouping below.
  std::vector<uint64_t> live_counts;
  live_counts.reserve(segments.size());
  size_t physical_docs = 0;
  size_t live_docs = 0;
  for (const auto &segment : segments) {
    if (optimize_stop_.load(std::memory_order_relaxed)) {
      return tl::make_unexpected(Status::Cancelled());
    }
    auto s = segment->check_compaction_doc_ids();
    CHECK_RETURN_STATUS_EXPECTED(s);
    const auto live = segment->doc_count(filter);
    live_counts.push_back(live);
    if (live == 0) {
      expired->push_back(segment->id());
      continue;
    }
    physical_docs += segment->doc_count();
    live_docs += live;
    for (const auto &block : segment->meta()->persisted_blocks()) {
      custom_fts = custom_fts || block.fts_base_.has_value();
    }
  }
  if (physical_docs == 0) return tasks;

  const bool purge_deleted_docs =
      live_docs < physical_docs * (1 - COMPACT_DELETE_RATIO_THRESHOLD);

  std::vector<Segment::Ptr> group;
  auto prepare_group = [&]() -> Status {
    // Merges and purges rebuild ordinary inverted indexes from forward
    // data. ReduceFts reads postings directly from either source format.
    if (group.size() == 1 && !purge_deleted_docs) {
      const auto &segment = group.front();
      auto decision = segment->prepare_for_reuse(&optimize_stop_);
      if (!decision) {
        return decision.error();
      }
      if (*decision == Segment::ReuseDecision::kReuse) {
        if (!segment->all_vector_index_ready()) {
          tasks.push_back(
              SegmentTask::CreateCreateVectorIndexTask(CreateVectorIndexTask{
                  segment, "", nullptr, concurrency,
                  version_manager_->fts_retirement(),
                  custom_fts || version_manager_->uses_commit_record()}));
        }
        // Only reused inputs need a standalone rewrite. Compaction already
        // emits a custom container and expired inputs leave the manifest.
        if (schema->has_fts_field()) {
          const auto &blocks = segment->meta()->persisted_blocks();
          if (std::any_of(blocks.begin(), blocks.end(), is_legacy_fts)) {
            tasks.push_back(SegmentTask::CreateRewriteFtsTask({segment, {}}));
          }
        }
        return Status::OK();
      }
    }

    tasks.push_back(SegmentTask::CreateCompactTask(
        CompactTask{path_, schema, group, allocate_segment_id_for_tmp_segment(),
                    purge_deleted_docs ? filter : nullptr,
                    !options_.enable_mmap_, concurrency}));
    return Status::OK();
  };

  const auto fts_fields = schema->fts_fields();
  std::vector<fts::FtsCompactionBudget> field_budgets;
  std::vector<fts::FtsCompactionBudget::Estimate> estimates;
  auto add_to_group = [&] {
    // Custom sources cost the same for every field. Keep one budget until
    // the first legacy source, then carry the common charges into each field.
    if (field_budgets.empty()) {
      field_budgets.resize(estimates.size());
    } else if (field_budgets.size() < estimates.size()) {
      const auto common = field_budgets.front();
      field_budgets.resize(estimates.size(), common);
    }
    for (size_t i = 0; i < field_budgets.size(); ++i) {
      auto &estimate = estimates.size() == 1 ? estimates.front() : estimates[i];
      if (!field_budgets[i].add(estimate)) {
        return false;
      }
    }
    return true;
  };

  const auto max_docs = schema->max_doc_count_per_segment();
  size_t group_docs = 0;
  for (size_t i = 0; i < segments.size(); ++i) {
    if (optimize_stop_.load(std::memory_order_relaxed)) {
      return tl::make_unexpected(Status::Cancelled());
    }
    if (live_counts[i] == 0) {
      continue;
    }
    const auto &segment = segments[i];
    if (custom_fts) {
      const auto &blocks = segment->meta()->persisted_blocks();
      const bool legacy =
          std::any_of(blocks.begin(), blocks.end(), is_legacy_fts);
      if (legacy && !fts_fields.empty()) {
        // Refine only the SST bound of a field whose budget would split the
        // group. Other fields need no dictionary scan for that decision.
        estimates.resize(fts_fields.size());
        for (size_t field_id = 0; field_id < fts_fields.size(); ++field_id) {
          auto field = segment->get_fts_indexer(fts_fields[field_id]->name());
          auto &estimate = estimates[field_id];
          estimate.bytes = fts::LegacyFtsWorkspaceBound(field);
          estimate.measure = [field] {
            return fts::MeasureLegacyFtsWorkspace(field);
          };
        }
      } else {
        estimates.assign(1, {fts::FtsSourceWorkspaceBound(!legacy), {}});
      }
    }
    // Do not scan a dictionary to join segments that must split by row count.
    const auto docs =
        purge_deleted_docs ? live_counts[i] : segment->doc_count();
    if ((!group.empty() && group_docs + docs > max_docs) || !add_to_group()) {
      auto s = prepare_group();
      CHECK_RETURN_STATUS_EXPECTED(s);
      group.clear();
      group_docs = 0;
      // A split discards all tentative field charges. Every field of one
      // source fits a fresh group, using any measurements just made.
      field_budgets.clear();
      (void)add_to_group();
    }
    group.push_back(segment);
    group_docs += docs;
  }

  auto s = prepare_group();
  CHECK_RETURN_STATUS_EXPECTED(s);
  return tasks;
}

Status CollectionImpl::validate(const std::string &column,
                                const FieldSchema::Ptr &schema,
                                const std::string &expression,
                                const std::string &rename, ColumnOp op) {
  auto check_data_type = [&](const FieldSchema *field) -> Status {
    if (field->data_type() < DataType::INT32 ||
        field->data_type() > DataType::DOUBLE) {
      return Status::InvalidArgument(
          "Invalid schema: this operation requires a numeric field; field[",
          field->name(), "] has type ",
          DataTypeCodeBook::AsString(field->data_type()));
    }
    return Status::OK();
  };

  switch (op) {
    case ColumnOp::ADD: {
      if (schema == nullptr) {
        return Status::InvalidArgument(
            "Invalid schema: field schema must not be null");
      }

      if (schema_->has_field(schema->name())) {
        return Status::InvalidArgument("Invalid schema: field[", schema->name(),
                                       "] already exists");
      }

      auto s = schema->validate();
      CHECK_RETURN_STATUS(s);

      s = check_data_type(schema.get());
      CHECK_RETURN_STATUS(s);

      if (schema_->forward_fields().size() >= kMaxScalarFieldSize) {
        return Status::InvalidArgument(
            "Invalid schema: cannot add field; collection already has ",
            kMaxScalarFieldSize, " scalar fields");
      }

      if (expression.empty() && !schema->nullable()) {
        return Status::InvalidArgument("Invalid schema: non-nullable field[",
                                       schema->name(),
                                       "] requires an expression when added");
      }

      break;
    }
    case ColumnOp::ALTER: {
      if (column.empty()) {
        return Status::InvalidArgument(
            "Invalid schema: field name must not be empty");
      }

      if (!schema_->has_field(column)) {
        return Status::InvalidArgument("Invalid schema: field[",
                                       format_name(column), "] not found");
      }

      if (!rename.empty() && schema) {
        return Status::InvalidArgument(
            "Invalid schema: cannot specify both rename and new column schema");
      }

      auto *old_field_schema = schema_->get_field(column);
      auto s = check_data_type(old_field_schema);
      CHECK_RETURN_STATUS(s);

      if (!rename.empty()) {
        // rename case
        s = validate_field_name(rename);
        CHECK_RETURN_STATUS(s);
        if (schema_->has_field(rename)) {
          return Status::InvalidArgument("Invalid schema: field[", rename,
                                         "] already exists");
        }
      } else {
        // schema change case
        if (!schema) {
          return Status::InvalidArgument(
              "Invalid schema: field schema must not be null");
        }

        s = schema->validate();
        CHECK_RETURN_STATUS(s);

        if (!schema->nullable() && old_field_schema->nullable()) {
          return Status::InvalidArgument(
              "Invalid schema: cannot make a nullable field non-nullable");
        }

        if (*old_field_schema == *schema) {
          // equal schema
          return Status::OK();
        }

        s = check_data_type(schema.get());
        CHECK_RETURN_STATUS(s);
      }

      break;
    }
    case ColumnOp::DROP: {
      if (!schema_->has_field(column)) {
        return Status::InvalidArgument("Invalid schema: field[",
                                       format_name(column), "] not found");
      }

      if (schema_->fields().size() <= 1) {
        return Status::InvalidArgument(
            "Invalid schema: cannot drop the last field in a collection");
      }

      auto *old_field_schema = schema_->get_field(column);
      auto s = check_data_type(old_field_schema);
      CHECK_RETURN_STATUS(s);
      break;
    }
    default:
      break;
  }

  return Status::OK();
}

Status CollectionImpl::add_column(const FieldSchema::Ptr &column_schema,
                                  const std::string &expression,
                                  const AddColumnOptions &options) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);
  auto reclaim = reclaim_after_maintenance();

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("add_column"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  CHECK_RETURN_STATUS(check_write_state());

  auto field_copy =
      column_schema ? std::make_shared<FieldSchema>(*column_schema) : nullptr;
  auto s = validate("", field_copy, expression, "", ColumnOp::ADD);
  CHECK_RETURN_STATUS(s);

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  s = new_schema->add_field(field_copy);
  CHECK_RETURN_STATUS(s);

  s = freeze_writer_for_maintenance();
  CHECK_RETURN_STATUS(s);

  auto old_writing_segment = writing_segment_;
  Version new_version = version_manager_->get_current_version();

  // add column on segment manager
  if (version_manager_->uses_commit_record()) {
    return commit_column_change(new_schema, [&](Segment *segment) {
      return segment->add_column(field_copy, expression, options);
    });
  }
  // Prepare column across all persisted segments without mutating live state.
  SegmentManager::PreparedColumnBatch prepared_batch;
  s = segment_manager_->prepare_add_column(
      field_copy, expression, options.concurrency_, &prepared_batch);
  CHECK_RETURN_STATUS(s);

  auto min_doc_id = writing_segment_->meta()->min_doc_id();

  // update new version
  new_version.set_schema(*new_schema);

  auto new_segment_metas = prepared_batch.segment_metas();
  for (auto &meta : new_segment_metas) {
    s = new_version.update_persisted_segment_meta(meta);
    CHECK_RETURN_STATUS(s);
  }

  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, std::move(new_version), min_doc_id,
      [&]() { prepared_batch.disarm_all(); }, false);
  CHECK_RETURN_STATUS(s);

  prepared_batch.publish_all();
  prepared_batch.rebuild_read_states();
  prepared_batch.release_replaced_handles();
  retire_writing_segment(old_writing_segment);
  prepared_batch.retire_artifacts();
  return Status::OK();
}

Status CollectionImpl::drop_column(const std::string &column_name) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);
  auto reclaim = reclaim_after_maintenance();

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("drop_column"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  CHECK_RETURN_STATUS(check_write_state());

  // validate
  auto s = validate(column_name, nullptr, "", "", ColumnOp::DROP);
  CHECK_RETURN_STATUS(s);

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  s = new_schema->drop_field(column_name);
  CHECK_RETURN_STATUS(s);

  s = freeze_writer_for_maintenance();
  CHECK_RETURN_STATUS(s);

  auto old_writing_segment = writing_segment_;
  Version new_version = version_manager_->get_current_version();

  // drop column on segment manager
  if (version_manager_->uses_commit_record()) {
    return commit_column_change(new_schema, [&](Segment *segment) {
      return segment->drop_column(column_name);
    });
  }
  SegmentManager::PreparedColumnBatch prepared_batch;
  s = segment_manager_->prepare_drop_column(column_name, &prepared_batch);
  CHECK_RETURN_STATUS(s);

  auto min_doc_id = writing_segment_->meta()->min_doc_id();

  // update new version
  new_version.set_schema(*new_schema);

  auto new_segment_metas = prepared_batch.segment_metas();
  for (auto &meta : new_segment_metas) {
    s = new_version.update_persisted_segment_meta(meta);
    CHECK_RETURN_STATUS(s);
  }

  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, std::move(new_version), min_doc_id,
      [&]() { prepared_batch.disarm_all(); }, false);
  CHECK_RETURN_STATUS(s);

  prepared_batch.publish_all();
  prepared_batch.rebuild_read_states();
  prepared_batch.release_replaced_handles();
  retire_writing_segment(old_writing_segment);
  prepared_batch.retire_artifacts();
  return Status::OK();
}

Status CollectionImpl::alter_column(const std::string &column_name,
                                    const std::string &rename,
                                    const FieldSchema::Ptr &new_column_schema,
                                    const AlterColumnOptions &options) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);
  auto reclaim = reclaim_after_maintenance();

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("alter_column"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  CHECK_RETURN_STATUS(check_write_state());

  auto field_copy = new_column_schema
                        ? std::make_shared<FieldSchema>(*new_column_schema)
                        : nullptr;
  auto s = validate(column_name, field_copy, "", rename, ColumnOp::ALTER);
  CHECK_RETURN_STATUS(s);

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  if (!rename.empty()) {
    field_copy =
        std::make_shared<FieldSchema>(*schema_->get_field(column_name));
    field_copy->set_name(rename);
  }

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  s = new_schema->alter_field(column_name, field_copy);
  CHECK_RETURN_STATUS(s);

  s = freeze_writer_for_maintenance();
  CHECK_RETURN_STATUS(s);

  auto old_writing_segment = writing_segment_;
  Version new_version = version_manager_->get_current_version();

  // alter column on segment manager
  if (version_manager_->uses_commit_record()) {
    return commit_column_change(new_schema, [&](Segment *segment) {
      return segment->alter_column(column_name, field_copy, options);
    });
  }
  // Prepare column across all persisted segments without mutating live state.
  SegmentManager::PreparedColumnBatch prepared_batch;
  s = segment_manager_->prepare_alter_column(
      column_name, field_copy, options.concurrency_, &prepared_batch);
  CHECK_RETURN_STATUS(s);

  auto min_doc_id = writing_segment_->meta()->min_doc_id();

  // update new version
  new_version.set_schema(*new_schema);

  auto new_segment_metas = prepared_batch.segment_metas();
  for (auto &meta : new_segment_metas) {
    s = new_version.update_persisted_segment_meta(meta);
    CHECK_RETURN_STATUS(s);
  }

  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, std::move(new_version), min_doc_id,
      [&]() { prepared_batch.disarm_all(); }, false);
  CHECK_RETURN_STATUS(s);

  prepared_batch.publish_all();
  prepared_batch.rebuild_read_states();
  prepared_batch.release_replaced_handles();
  retire_writing_segment(old_writing_segment);
  prepared_batch.retire_artifacts();
  return Status::OK();
}

Result<WriteResults> CollectionImpl::insert(std::vector<Doc> &docs) {
  return write_impl(docs, WriteMode::INSERT);
}

Result<WriteResults> CollectionImpl::update(std::vector<Doc> &docs) {
  return write_impl(docs, WriteMode::UPDATE);
}

Result<WriteResults> CollectionImpl::upsert(std::vector<Doc> &docs) {
  return write_impl(docs, WriteMode::UPSERT);
}

Status CollectionImpl::check_wal_payload_size(const Doc &doc) const {
  std::vector<uint8_t> bytes;
  try {
    bytes = doc.serialize();
  } catch (const std::length_error &) {
    return Status::InvalidArgument("Document exceeds WAL length limit");
  } catch (const std::bad_alloc &) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Unable to serialize WAL document");
  }
  if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::InvalidArgument("Document exceeds WAL length limit");
  }
  if (version_manager_ && version_manager_->use_fts_runs() && schema_ &&
      schema_->has_fts_field()) {
    return WalOperation::CheckPayloadSize(bytes.size());
  }
  return Status::OK();
}

Status CollectionImpl::resolve_update_doc(const Doc &doc, Doc::Ptr *out_doc,
                                          uint64_t *out_doc_id) const {
  uint64_t doc_id = INVALID_DOC_ID;
  auto s = id_map_->get(doc.pk_ref(), &doc_id);
  CHECK_RETURN_STATUS(s);
  if (doc_id == INVALID_DOC_ID) {
    return Status::NotFound("doc with id '", doc.pk_ref(), "' not found");
  }
  if (delete_store_->is_deleted(doc_id)) {
    return Status::NotFound("doc with id '", doc.pk_ref(),
                            "' has been deleted");
  }

  auto segment = find_segment_by_doc_id(doc_id, get_all_segments_unsafe());
  if (!segment) {
    LOG_WARN("doc_id: %zu segment not found", (size_t)doc_id);
    return Status::InternalError("Segment not found");
  }

  Doc::Ptr old_doc;
  try {
    auto old_doc_res = segment->fetch_doc_result(doc_id, std::nullopt, true);
    if (!old_doc_res.has_value()) {
      return old_doc_res.error();
    }
    old_doc = std::move(old_doc_res.value());
    if (!old_doc) {
      LOG_WARN("doc_id: %zu fetch doc failed", (size_t)doc_id);
      return Status::InternalError("Fetch doc failed");
    }
    old_doc->merge(doc);
  } catch (const std::bad_alloc &) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, "Cannot read row for update");
  }
  *out_doc = std::move(old_doc);
  *out_doc_id = doc_id;
  return Status::OK();
}

Status CollectionImpl::handle_update(Doc &doc,
                                     Segment::PublicationLock *publication) {
  Doc::Ptr old_doc;
  uint64_t doc_id = INVALID_DOC_ID;
  auto s = resolve_update_doc(doc, &old_doc, &doc_id);
  CHECK_RETURN_STATUS(s);
  return writing_segment_->update(*old_doc, doc_id, publication);
}

Result<WriteResults> CollectionImpl::write_impl(std::vector<Doc> &docs,
                                                WriteMode mode) {
  CHECK_READONLY_RETURN_STATUS_EXPECTED();

  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  for (auto &&doc : docs) {
    auto s = doc.validate_and_sanitize(schema_, mode == WriteMode::UPDATE);
    CHECK_RETURN_STATUS_EXPECTED(s);
  }

  WriteResults results;
  // validate write batch size
  if (docs.size() > kMaxWriteBatchSize) {
    CHECK_RETURN_STATUS_EXPECTED(Status::InvalidArgument(
        "Too many docs: ", docs.size(), " exceeds max write batch size of ",
        kMaxWriteBatchSize));
  }

  std::lock_guard writer(write_batch_mtx_);
  // Keep a batch together under reader contention. FTS preparation releases
  // the publication lock while encoding private rows or draining a writer.
  Segment::PublicationLock publication(write_mtx_);
  CHECK_RETURN_STATUS_EXPECTED(check_write_state());

  {
    auto s = publish_pending_segment_switch();
    CHECK_RETURN_STATUS_EXPECTED(s);
  }
  for (auto &&doc : docs) {
    Doc::Ptr resolved_update;
    uint64_t resolved_update_id = INVALID_DOC_ID;
    if (need_switch_to_new_segment()) {
      Status precheck;
      if (mode == WriteMode::INSERT) {
        uint64_t existing_id = INVALID_DOC_ID;
        precheck = id_map_->get(doc.pk_ref(), &existing_id);
        if (precheck.ok() && existing_id != INVALID_DOC_ID) {
          precheck = Status::AlreadyExists("doc with id '", doc.pk_ref(),
                                           "' already exists");
        }
        if (precheck.ok()) {
          precheck = check_wal_payload_size(doc);
        }
      } else if (mode == WriteMode::UPSERT) {
        precheck = check_wal_payload_size(doc);
      } else if (mode == WriteMode::UPDATE) {
        precheck =
            resolve_update_doc(doc, &resolved_update, &resolved_update_id);
        if (precheck.ok()) {
          precheck = check_wal_payload_size(*resolved_update);
        }
      } else {
        precheck = Status::InvalidArgument("Invalid write mode");
      }
      if (!precheck.ok()) {
        results.push_back(precheck);
        CHECK_RETURN_STATUS_EXPECTED(check_write_state());
        continue;
      }
      auto s = writing_segment_->drain_fts_before_switch(publication);
      CHECK_RETURN_STATUS_EXPECTED(s);
      s = switch_to_new_segment_for_writing();
      CHECK_RETURN_STATUS_EXPECTED(s);
    }

    Status s;

    switch (mode) {
      case WriteMode::UPSERT:
        s = writing_segment_->upsert(doc, &publication);
        break;
      case WriteMode::UPDATE:
        if (resolved_update) {
          s = writing_segment_->update(*resolved_update, resolved_update_id,
                                       &publication);
        } else {
          s = handle_update(doc, &publication);
        }
        break;
      case WriteMode::INSERT:
        s = writing_segment_->insert(doc, &publication);
        break;
      default:
        s = Status::InvalidArgument("Invalid write mode");
    }

    results.push_back(s);
    if (!s.ok()) {
      CHECK_RETURN_STATUS_EXPECTED(check_write_state());
    }
  }

  return results;
}

bool CollectionImpl::need_switch_to_new_segment() const {
  return writing_segment_->doc_count() >= schema_->max_doc_count_per_segment();
}

Status CollectionImpl::commit_column_change(
    const CollectionSchema::Ptr &new_schema,
    const std::function<Status(Segment *)> &change) {
  const auto old_version = version_manager_->get_current_version();
  Version candidate = old_version;
  std::vector<Segment::PreparedColumnCopy> prepared;
  bool preserve_outputs = false;
  auto finish = ailego::ScopeGuard::Make([&] {
    for (const auto &copy : prepared) {
      if (preserve_outputs) {
        copy.files->preserve();
      } else {
        copy.files->retire_from_disk();
      }
    }
  });
  for (const auto &source : segment_manager_->get_segments()) {
    auto copy = source->prepare_column_change(allocate_segment_id(), change);
    if (!copy) {
      return copy.error();
    }
    prepared.push_back(std::move(*copy));
    auto status = candidate.remove_persisted_segment_meta(source->id());
    CHECK_RETURN_STATUS(status);
    status =
        candidate.add_persisted_segment_meta(prepared.back().segment->meta());
    CHECK_RETURN_STATUS(status);
  }
  candidate.set_schema(*new_schema);
  auto old_writer = writing_segment_;
  auto status = commit_schema_change_with_new_writing_segment(
      new_schema, old_writer, std::move(candidate),
      old_writer->meta()->min_doc_id());
  preserve_outputs = status.ok() || version_manager_->requires_recovery();
  return status;
}

void CollectionImpl::retire_writing_segment(
    const Segment::Ptr &old_writing_segment) noexcept {
  if (!old_writing_segment) {
    return;
  }
  try {
    auto s = old_writing_segment->destroy();
    if (!s.ok()) {
      LOG_WARN("Failed to retire old writing segment: %s", s.message().c_str());
    }
  } catch (...) {
  }
}

Status CollectionImpl::commit_schema_change_with_new_writing_segment(
    const CollectionSchema::Ptr &new_schema,
    const Segment::Ptr &old_writing_segment, Version new_version,
    uint64_t writing_min_doc_id, const std::function<void()> &on_committed,
    bool retire_old_writing_segment) {
  bool old_requires_commit_record = false;
  std::vector<SegmentMeta::Ptr> old_persisted_metas;
  {
    const Version old_version = version_manager_->get_current_version();
    old_requires_commit_record = old_version.requires_commit_record();
    old_persisted_metas = old_version.persisted_segment_metas();
  }
  auto seg_options =
      SegmentOptions{false, options_.enable_mmap_, options_.max_buffer_size_,
                     options_.wal_sync_interval_ms_};
  const bool use_run_writer = use_fts_runs_after_schema_change(*new_schema);
  auto new_writing_segment = Segment::CreateAndOpen(
      path_, *new_schema, allocate_segment_id(), writing_min_doc_id, id_map_,
      delete_store_, version_manager_, seg_options, use_run_writer);
  if (!new_writing_segment) {
    return new_writing_segment.error();
  }
  bool committed = false;
  AILEGO_DEFER([&]() {
    if (!committed && !version_manager_->requires_recovery()) {
      retire_writing_segment(new_writing_segment.value());
    }
  });
  new_version.set_use_fts_runs(use_run_writer);
  new_version.reset_writing_segment_meta(new_writing_segment.value()->meta());
  new_version.set_next_segment_id(segment_id_allocator_.load());

  bool durable = use_run_writer || old_requires_commit_record ||
                 version_manager_->uses_commit_record();
  const auto metas = new_version.persisted_segment_metas();
  for (const auto &meta : metas) {
    for (const auto &block : meta->persisted_blocks()) {
      durable = durable || block.fts_base_.has_value();
    }
  }
  std::unique_ptr<SegmentManager::PreparedUpdate> publication;
  if (durable) {
    auto s = old_writing_segment->checkpoint_for_fts();
    CHECK_RETURN_STATUS(s);
    for (const auto &source : segment_manager_->get_segments()) {
      s = source->checkpoint_for_fts();
      CHECK_RETURN_STATUS(s);
    }
    s = new_writing_segment.value()->checkpoint_for_fts();
    CHECK_RETURN_STATUS(s);
    std::vector<Segment::Ptr> replacements;
    for (const auto &meta : metas) {
      auto opened = Segment::Open(path_, *new_schema, *meta, id_map_,
                                  delete_store_, version_manager_,
                                  SegmentOptions{true, options_.enable_mmap_});
      if (!opened) {
        return opened.error();
      }
      s = (*opened)->checkpoint_for_fts();
      CHECK_RETURN_STATUS(s);
      replacements.push_back(std::move(*opened));
    }
    std::vector<SegmentID> removals;
    for (const auto &old : old_persisted_metas) {
      if (std::none_of(metas.begin(), metas.end(), [&](const auto &meta) {
            return meta->id() == old->id();
          })) {
        removals.push_back(old->id());
      }
    }
    auto prepared = segment_manager_->prepare_update(replacements, removals);
    if (!prepared) {
      return prepared.error();
    }
    publication = std::move(*prepared);
  }
  const bool next_use_fts_runs = new_version.use_fts_runs();
  auto s = version_manager_->checkpoint(new_version);
  if (s.ok() || version_manager_->requires_recovery()) {
    // Disarm/preserve candidate files whenever the new manifest was persisted
    // or its outcome is uncertain, so reopening never references deleted files.
    if (on_committed) {
      on_committed();
    }
  }
  CHECK_RETURN_STATUS(s);
  committed = true;
  // Drop candidate's previous manifest/delete pins without allocating (MSVC
  // std::unordered_map default construction allocates a sentinel node) so
  // retired manifests are reclaimed immediately under post-commit OOM.
  new_version.release_pins();
  version_manager_->fts_retirement()->retry();

  version_manager_->select_fts_runs(next_use_fts_runs);
  schema_ = new_schema;
  writing_segment_ = new_writing_segment.value();
  if (publication) {
    segment_manager_->publish_update(std::move(publication));
  }
  if (retire_old_writing_segment) {
    retire_writing_segment(old_writing_segment);
  }

  return Status::OK();
}

bool CollectionImpl::has_pending_segment_switch() const {
  return pending_segment_switch_version_.has_value() ||
         (writing_segment_ && writing_segment_->requires_writer_switch());
}

Status CollectionImpl::commit_pending_segment_switch() {
  if (!pending_segment_switch_version_) {
    return Status::OK();
  }
  auto s = version_manager_->checkpoint(*pending_segment_switch_version_);
  CHECK_RETURN_STATUS(s);
  pending_segment_switch_version_.reset();
  return Status::OK();
}

Status CollectionImpl::publish_pending_segment_switch() {
  auto s = commit_pending_segment_switch();
  CHECK_RETURN_STATUS(s);
  if (writing_segment_ && writing_segment_->requires_writer_switch()) {
    return switch_to_new_segment_for_writing();
  }
  return Status::OK();
}

Status CollectionImpl::freeze_writer_for_maintenance(Segment::DumpMode mode,
                                                     Segment::Ptr *prepared) {
  if (writing_segment_->has_record() ||
      writing_segment_->requires_writer_switch()) {
    return switch_to_new_segment_for_writing(mode, prepared);
  }
  return commit_pending_segment_switch();
}

Result<Segment::Ptr> CollectionImpl::create_writing_segment(uint64_t min_doc_id,
                                                            bool upgrade_fts) {
  return Segment::CreateAndOpen(
      path_, *schema_, allocate_segment_id(), min_doc_id, id_map_,
      delete_store_, version_manager_,
      SegmentOptions{false, options_.enable_mmap_, options_.max_buffer_size_,
                     options_.wal_sync_interval_ms_},
      upgrade_fts);
}

Status CollectionImpl::switch_to_new_segment_for_writing(
    Segment::DumpMode mode, Segment::Ptr *prepared, bool upgrade_fts,
    const std::atomic<bool> *stop_flag) {
  CHECK_RETURN_STATUS(check_write_state());
  auto s = commit_pending_segment_switch();
  CHECK_RETURN_STATUS(s);
  fts::FtsWritingSchema::Ptr analysis;
  if (upgrade_fts) {
    if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
      return Status::Cancelled();
    }
    CHECK_RETURN_STATUS(check_legacy_fts_terms(stop_flag));
    auto admission = admit_fts_schema(schema_->fts_fields(), &analysis);
    CHECK_RETURN_STATUS(admission);
  }
  if (!writing_segment_->requires_writer_switch() &&
      writing_segment_->doc_count() == 0) {
    return writing_segment_->flush();
  }

  if (upgrade_fts || version_manager_->uses_commit_record() ||
      (version_manager_->prefer_sealed_fts() && schema_->has_fts_field())) {
    auto switched = segment_manager_->switch_fts_writer(
        &writing_segment_, version_manager_,
        [&](uint64_t min_doc_id) -> Result<SegmentManager::FtsSuccessor> {
          if (prepared && *prepared) {
            (*prepared)->set_initial_doc_id(min_doc_id);
            return SegmentManager::FtsSuccessor{std::move(*prepared),
                                                segment_id_allocator_.load()};
          }
          auto next = create_writing_segment(min_doc_id, upgrade_fts);
          if (!next) {
            return tl::make_unexpected(next.error());
          }
          return SegmentManager::FtsSuccessor{*next,
                                              segment_id_allocator_.load()};
        },
        {}, stop_flag);
    if (switched.ok() && upgrade_fts) {
      version_manager_->select_fts_runs(true);
    }
    return switched;
  }

  if (!writing_segment_->is_frozen()) {
    s = writing_segment_->dump(mode);
    CHECK_RETURN_STATUS(s);
  }

  const auto min_doc_id = writing_segment_->meta()->max_doc_id() + 1;
  Segment::Ptr local;
  // optimize owns its prepared writer until we move it into writing_segment_.
  bool installed = false;
  AILEGO_DEFER([&]() {
    if (!installed) {
      pending_segment_switch_version_.reset();
      retire_writing_segment(local);
    }
  });
  auto &next = prepared ? *prepared : local;
  if (next) {
    next->set_initial_doc_id(min_doc_id);
  } else {
    auto result = create_writing_segment(min_doc_id);
    if (!result) {
      return result.error();
    }
    next = std::move(result.value());
  }

  Version version = version_manager_->get_current_version();
  auto persisted_meta =
      std::make_shared<SegmentMeta>(*writing_segment_->meta());
  persisted_meta->remove_writing_forward_block();
  s = version.add_persisted_segment_meta(persisted_meta);
  CHECK_RETURN_STATUS(s);
  version.reset_writing_segment_meta(next->meta());
  version.set_next_segment_id(segment_id_allocator_.load());

  // Moving Version into an empty optional can allocate on MSVC. Do it while
  // the old writer is still installed and the new one can safely be retired.
  pending_segment_switch_version_.emplace(std::move(version));
  s = segment_manager_->add_segment(writing_segment_);
  CHECK_RETURN_STATUS(s);
  writing_segment_->remove_writing_forward_block();
  writing_segment_ = std::move(next);
  installed = true;

  return commit_pending_segment_switch();
}

Result<WriteResults> CollectionImpl::delete_(
    const std::vector<std::string> &pks) {
  CHECK_READONLY_RETURN_STATUS_EXPECTED();

  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  std::lock_guard writer(write_batch_mtx_);
  std::lock_guard write_lock(write_mtx_);
  CHECK_RETURN_STATUS_EXPECTED(check_write_state());
  {
    auto s = publish_pending_segment_switch();
    CHECK_RETURN_STATUS_EXPECTED(s);
  }
  WriteResults results;
  for (auto &&pk : pks) {
    Status s = writing_segment_->Delete(pk);
    results.push_back(s);
    if (!s.ok()) {
      CHECK_RETURN_STATUS_EXPECTED(check_write_state());
    }
  }

  return results;
}

Status CollectionImpl::delete_by_filter(const std::string &filter) {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

  SearchQuery query;
  query.filter_ = filter;
  query.topk_ = INT32_MAX;
  query.output_fields_ = std::vector<std::string>{};
  query.include_doc_id_ = true;

  std::lock_guard writer(write_batch_mtx_);
  // The matched set decides what gets deleted, so it must reflect one
  // collection state: hold write_mtx_ shared across the scan to exclude
  // concurrent write batches. Plain queries tolerate a mid-write view and skip
  // this; delete needs the stronger guarantee.
  auto ret = [&]() -> Result<std::vector<uint64_t>> {
    std::shared_lock write_lock(write_mtx_);
    CHECK_RETURN_STATUS_EXPECTED(check_write_state());
    return sql_engine_->execute_doc_ids(schema_, std::move(query),
                                        get_all_segments_unsafe());
  }();
  if (!ret.has_value()) {
    return ret.error();
  }

  // TODO: The granularity of the write_lock is too coarse.
  std::lock_guard write_lock(write_mtx_);
  CHECK_RETURN_STATUS(check_write_state());
  {
    auto s = publish_pending_segment_switch();
    CHECK_RETURN_STATUS(s);
  }
  for (uint64_t doc_id : ret.value()) {
    Status s = writing_segment_->Delete(doc_id);
    if (!s.ok()) {
      LOG_ERROR("Delete doc_id: %zu failed", (size_t)doc_id);
      return s;
    }
  }

  return Status::OK();
}

Result<DocPtrList> CollectionImpl::query(const SearchQuery &query) const {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  return query_unsafe(query);
}

void CollectionImpl::prepare_query_internal_ids() {
  read_only_segments_ = get_all_segments();
  for (const auto &field : schema_->vector_fields()) {
    if (!field->is_dense_vector()) continue;
    const auto *index_params =
        dynamic_cast<const VectorIndexParams *>(field->index_params().get());
    QueryInternalIdsField resolved{field.get(), {}};
    if (index_params) resolved.metric_type = index_params->metric_type();
    resolved.indexers.reserve(read_only_segments_.size());
    for (const auto &segment : read_only_segments_) {
      CombinedVectorColumnIndexer::Ptr indexer;
      if (index_params) {
        indexer =
            index_params->quantize_type() == QuantizeType::UNDEFINED
                ? segment->get_combined_vector_indexer(field->name())
                : segment->get_quant_combined_vector_indexer(field->name());
      }
      resolved.indexers.push_back(std::move(indexer));
    }
    if (resolved.indexers.size() == 1 && resolved.indexers[0] &&
        !read_only_segments_[0]->get_filter() &&
        read_only_segments_[0]->has_identity_doc_ids()) {
      const auto [primary, reference] =
          resolved.indexers[0]->single_block_indexers();
      if (primary) {
        resolved.primary = primary;
        resolved.reference = reference;
      }
    }
    query_internal_ids_fields_.emplace(field->name(), std::move(resolved));
  }
}

Result<InternalIdsQueryResult> CollectionImpl::query_internal_ids_fallback(
    const SearchQuery &query, bool return_scores) const {
  SearchQuery fallback = query;
  fallback.include_vector_ = false;
  fallback.include_doc_id_ = true;
  fallback.output_fields_ = std::vector<std::string>{};
  auto docs = query_unsafe(fallback);
  if (!docs) {
    return tl::make_unexpected(docs.error());
  }

  const size_t topk = static_cast<size_t>(query.topk_);
  InternalIdsQueryResult out;
  out.ids.resize(topk, int64_t{-1});
  if (return_scores) {
    out.scores.resize(topk, std::numeric_limits<float>::quiet_NaN());
  }
  const size_t count = std::min(topk, docs->size());
  for (size_t i = 0; i < count; ++i) {
    const auto &doc = (*docs)[i];
    if (!doc) continue;
    out.ids[i] = static_cast<int64_t>(doc->doc_id());
    if (return_scores) out.scores[i] = doc->score();
  }
  return out;
}

Result<InternalIdsQueryResult> CollectionImpl::query_internal_ids(
    const SearchQuery &query, bool return_scores) const {
  std::shared_lock lock(schema_handle_mtx_);
  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);
  if (!options_.read_only_) {
    return tl::make_unexpected(Status::InvalidArgument(
        "query_internal_ids requires a read-only collection"));
  }
  if (query.include_vector_ || query.output_fields_.has_value()) {
    return tl::make_unexpected(Status::InvalidArgument(
        "query_internal_ids does not support result-field materialization"));
  }
  return query_internal_ids_unsafe(query, return_scores);
}

Result<InternalIdsQueryResult> CollectionImpl::query_internal_ids_unsafe(
    const SearchQuery &query, bool return_scores,
    bool preserve_refine_order) const {
  const auto &field_name = query.target_.field_name_;
  const auto field = query_internal_ids_fields_.find(field_name);
  if (!query.filter_.empty() || field == query_internal_ids_fields_.end()) {
    // Keep the optimized dense-vector paths below unchanged. Query shapes
    // outside that contract use the regular query engine for identical
    // validation, filtering, sparse-vector and FTS semantics, while this API
    // still returns only compact native buffers to the binding.
    return query_internal_ids_fallback(query, return_scores);
  }
  const auto *field_schema = field->second.schema;
  const auto query_status = query.validate(field_schema, nullptr);
  CHECK_RETURN_STATUS_EXPECTED(query_status);
  const auto vector_view = query.target_.get_vector_view();
  const void *query_vector = vector_view->query_vector_.data();
  const auto &query_params = query.target_.query_params_;
  const int topk = query.topk_;
  if (topk == 0) return InternalIdsQueryResult{};

  const auto &segments = read_only_segments_;
  const auto &indexers = field->second.indexers;
  InternalIdsQueryResult out;
  out.ids.resize(static_cast<size_t>(topk), int64_t{-1});
  // Segment merging needs scores even when the caller only requests IDs.
  if (return_scores || segments.size() > 1) {
    out.scores.resize(static_cast<size_t>(topk),
                      std::numeric_limits<float>::quiet_NaN());
  }
  const bool refine = query_params && query_params->is_using_refiner();
  if (field->second.primary && (!refine || field->second.reference)) {
    const core_interface::VectorData vector{
        core_interface::DenseVector{query_vector}};
    const auto status = ProximaEngineHelper::search_internal_ids(
        *field->second.primary, vector, query_params,
        static_cast<uint32_t>(topk), nullptr,
        refine ? field->second.reference : nullptr, out.ids.data(),
        out.scores.empty() ? nullptr : out.scores.data(),
        preserve_refine_order);
    CHECK_RETURN_STATUS_EXPECTED(status);
    return out;
  }

  vector_column_params::QueryParams params;
  params.topk = static_cast<uint32_t>(topk);
  params.data_type = field_schema->data_type();
  params.dimension = field_schema->dimension();
  params.query_params = query_params;
  vector_column_params::VectorData vector_data;
  vector_data.vector = vector_column_params::DenseVector{query_vector};

  std::vector<std::pair<float, int64_t>> candidates;
  if (segments.size() > 1) {
    candidates.reserve(static_cast<size_t>(topk) * segments.size());
  }
  bool searched = false;
  for (size_t segment_id = 0; segment_id < segments.size(); ++segment_id) {
    const auto &segment = segments[segment_id];
    const auto &indexer = indexers[segment_id];
    if (!indexer || !indexer->has_searchable_indexers()) continue;
    searched = true;
    auto filter = segment->get_filter();
    params.filter = filter.get();
    auto status = indexer->search_internal_ids(
        vector_data, params, out.ids.data(),
        out.scores.empty() ? nullptr : out.scores.data());
    CHECK_RETURN_STATUS_EXPECTED(status);
    // The read-only collection contract makes this property immutable.
    if (!segment->has_identity_doc_ids()) {
      status = segment->get_global_doc_ids(out.ids);
      CHECK_RETURN_STATUS_EXPECTED(status);
    }
    if (segments.size() == 1) return out;
    for (size_t i = 0; i < out.ids.size() && out.ids[i] != -1; ++i) {
      candidates.emplace_back(out.scores[i], out.ids[i]);
    }
  }
  if (!searched && !segments.empty()) {
    return tl::make_unexpected(Status::InvalidArgument(
        "query_internal_ids: no searchable vector index for field ",
        field_name));
  }

  const auto *index_params = dynamic_cast<const VectorIndexParams *>(
      field_schema->index_params().get());
  const MetricType metric =
      index_params ? index_params->metric_type() : MetricType::L2;
  const size_t keep = std::min(static_cast<size_t>(topk), candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + keep,
                    candidates.end(), [metric](const auto &a, const auto &b) {
                      return metric == MetricType::IP ? a.first > b.first
                                                      : a.first < b.first;
                    });
  for (size_t i = 0; i < keep; ++i) {
    out.ids[i] = candidates[i].second;
    out.scores[i] = candidates[i].first;
  }
  std::fill(out.ids.begin() + keep, out.ids.end(), int64_t{-1});
  if (return_scores) {
    std::fill(out.scores.begin() + keep, out.scores.end(),
              std::numeric_limits<float>::quiet_NaN());
  } else {
    out.scores.clear();
  }
  return out;
}

Result<std::vector<std::optional<std::string>>>
CollectionImpl::resolve_internal_ids(const std::vector<int64_t> &ids) const
    try {
  std::shared_lock lock(schema_handle_mtx_);
  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);
  if (!options_.read_only_) {
    return tl::make_unexpected(Status::InvalidArgument(
        "resolve_internal_ids requires a read-only collection"));
  }

  std::vector<std::optional<std::string>> resolved;
  resolved.reserve(ids.size());
  const std::optional<std::vector<std::string>> no_fields =
      std::vector<std::string>{};
  for (const auto id : ids) {
    if (id == -1) {
      resolved.emplace_back(std::nullopt);
      continue;
    }
    if (id < 0) {
      return tl::make_unexpected(Status::InvalidArgument(
          "resolve_internal_ids: ID must be non-negative or -1"));
    }
    const auto doc_id = static_cast<uint64_t>(id);
    if (delete_store_->is_deleted(doc_id)) {
      resolved.emplace_back(std::nullopt);
      continue;
    }
    const auto segment = find_segment_by_doc_id(doc_id, read_only_segments_);
    if (!segment || segment->doc_count_snapshot() == 0) {
      resolved.emplace_back(std::nullopt);
      continue;
    }
    auto doc_res = segment->fetch_doc_result(doc_id, no_fields, false);
    if (!doc_res.has_value()) {
      return tl::make_unexpected(doc_res.error());
    }
    const auto &doc = doc_res.value();
    if (!doc) {
      resolved.emplace_back(std::nullopt);
      continue;
    }
    resolved.emplace_back(doc->pk());
  }
  return resolved;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(
      Status(StatusCode::RESOURCE_EXHAUSTED, "Cannot read document keys"));
}

Result<DocPtrList> CollectionImpl::query(const MultiQuery &query) const {
  auto snapshot = query_result_snapshot_impl(query);
  if (!snapshot) {
    return tl::make_unexpected(snapshot.error());
  }
  return std::move(snapshot->docs);
}

Result<internal::QueryResultSnapshot>
CollectionImpl::query_result_snapshot_impl(const SearchQuery &query) const {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  auto docs = query_unsafe(query);
  if (!docs) {
    return tl::make_unexpected(docs.error());
  }
  // Snapshot the schema within the same critical section so it always matches
  // the one used by query_unsafe, even under concurrent DDL. The shared_ptr
  // only bumps the refcount; DDL uses clone-and-swap under the exclusive lock,
  // so this captured schema stays valid after the lock is released.
  std::shared_ptr<const CollectionSchema> schema_snapshot = schema_;
  return internal::QueryResultSnapshot{std::move(docs.value()),
                                       std::move(schema_snapshot)};
}

Result<DocPtrList> CollectionImpl::query_unsafe(
    const SearchQuery &query) const {
  std::shared_lock write_lock(write_mtx_);
  CHECK_RETURN_STATUS_EXPECTED(check_write_state());
  // When field_name_ is set, use get_field to retrieve the schema uniformly.
  // validate checks that the field type matches the query type
  // (FTS query requires an FTS field, vector query requires a vector field).
  const auto &field_name = query.target_.field_name_;
  const FieldSchema *field_schema =
      field_name.empty() ? nullptr : schema_->get_field(field_name);
  bool need_sanitize = false;
  auto s = query.validate(field_schema, &need_sanitize);
  CHECK_RETURN_STATUS_EXPECTED(s);

  // The immutable single-block dense route already implements search,
  // refinement and score normalization. Reuse it for ordinary Query when no
  // fields/vectors are requested, then materialize the public document result
  // in one batch. Keep topk == 0 on the general engine for its default limit.
  const bool no_fields = query.output_fields_.has_value()
                             ? query.output_fields_->empty()
                             : schema_->forward_fields().empty();
  if (options_.read_only_ && query.topk_ > 0 && !need_sanitize &&
      query.filter_.empty() && !query.include_vector_ && no_fields &&
      field_schema && field_schema->is_dense_vector() &&
      (field_schema->index_type() == IndexType::HNSW ||
       field_schema->index_type() == IndexType::VAMANA)) {
    const auto it = query_internal_ids_fields_.find(field_name);
    const bool refine = query.target_.query_params_ &&
                        query.target_.query_params_->is_using_refiner();
    if (it != query_internal_ids_fields_.end() && it->second.primary &&
        (!refine || it->second.reference)) {
      write_lock.unlock();
      auto result = query_internal_ids_unsafe(query, true, true);
      if (!result) {
        return tl::make_unexpected(result.error());
      }
      CombinedVectorColumnIndexer::sort_query_results(
          it->second.metric_type, result->ids.data(), result->scores.data(),
          result->ids.size());
      std::vector<int> rows;
      rows.reserve(result->ids.size());
      for (const auto id : result->ids) {
        if (id == -1) {
          break;
        }
        if (id < 0 || id > std::numeric_limits<int>::max()) {
          return tl::make_unexpected(
              Status::InternalError("Invalid dense query row ID"));
        }
        rows.push_back(static_cast<int>(id));
      }
      DocPtrList docs;
      if (rows.empty()) {
        return docs;
      }
      auto table = read_only_segments_[0]->fetch({USER_ID}, rows);
      if (table.status().IsOutOfMemory()) {
        return tl::make_unexpected(
            Status(StatusCode::RESOURCE_EXHAUSTED, table.status().message()));
      }
      if (!table.ok() ||
          (*table)->num_rows() != static_cast<int64_t>(rows.size())) {
        return tl::make_unexpected(
            Status::InternalError("Failed to fetch dense query primary keys"));
      }
      docs.reserve(rows.size());
      size_t offset = 0;
      for (const auto &chunk : (*table)->column(0)->chunks()) {
        const auto &keys = static_cast<const arrow::StringArray &>(*chunk);
        for (int64_t i = 0; i < keys.length(); ++i, ++offset) {
          auto doc = std::make_shared<Doc>();
          doc->set_pk(keys.GetString(i));
          doc->set_score(result->scores[offset]);
          if (query.include_doc_id_) {
            doc->set_doc_id(static_cast<uint64_t>(result->ids[offset]));
          }
          docs.push_back(std::move(doc));
        }
      }
      return docs;
    }
  }

  const SearchQuery *exec_query = &query;
  std::optional<SearchQuery> sanitized_query;
  if (need_sanitize) {
    // Sparse needs sanitization: make a mutable copy and sort indices in place.
    sanitized_query.emplace(query);
    auto ss = sanitize_sparse_vector(sanitized_query->target_, field_schema);
    CHECK_RETURN_STATUS_EXPECTED(ss);
    exec_query = &sanitized_query.value();
  }

  const bool hold_write_lock_for_fts =
      exec_query->target_.get_fts_clause() != nullptr && !options_.read_only_;
  if (!hold_write_lock_for_fts) {
    write_lock.unlock();
  }

  for (int attempt = 0; attempt < 2; ++attempt) {
    const bool started_without_deletions =
        !options_.read_only_ && delete_store_ && delete_store_->empty();
    auto segments = hold_write_lock_for_fts ? get_all_segments_unsafe()
                                            : get_all_segments();
    // FTS expressions still require validation when the collection is empty.
    if (segments.empty() && !exec_query->target_.get_fts_clause()) {
      return DocPtrList();
    }

    auto result = sql_engine_->execute(schema_, *exec_query, segments);
    if (attempt == 0 && result.has_value() && started_without_deletions &&
        !delete_store_->empty()) {
      // The first deletion arrived while this query ran unfiltered; reacquire
      // segments and rebuild the whole plan once with active delete filters.
      continue;
    }
    return result;
  }
  return tl::make_unexpected(Status::InternalError("Query execution failed"));
}

Result<internal::QueryResultSnapshot>
CollectionImpl::query_result_snapshot_impl(const MultiQuery &query) const {
  std::shared_lock lock(schema_handle_mtx_);
  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  auto schema = schema_;
  std::vector<FieldSchema::Ptr> fields;
  auto results = collect_subquery_results(query, fields);
  lock.unlock();
  if (!results) {
    return tl::make_unexpected(results.error());
  }
  if (results->empty()) {
    return internal::QueryResultSnapshot{{}, std::move(schema)};
  }
  // A user reranker can write to this collection. The docs and field schemas
  // belong to the completed recall and need neither collection lock.
  auto docs = reranker::rerank(query.rerank, *results, fields, query.topk);
  if (!docs) {
    return tl::make_unexpected(docs.error());
  }
  return internal::QueryResultSnapshot{std::move(*docs), std::move(schema)};
}

Result<std::vector<DocPtrList>> CollectionImpl::collect_subquery_results(
    const MultiQuery &query,
    std::vector<FieldSchema::Ptr> &field_schemas) const {
  std::shared_lock write_lock(write_mtx_);
  CHECK_RETURN_STATUS_EXPECTED(check_write_state());
  if (query.queries.size() < 2) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Invalid query: MultiQuery requires at least 2 sub-queries, got ",
        query.queries.size()));
  }

  if (auto s = validate_topk_and_output_fields(query.topk, query.output_fields);
      !s.ok()) {
    return tl::make_unexpected(s);
  }

  // Convert each SubQuery to a SearchQuery and validate.
  std::vector<SearchQuery> pending_queries;
  pending_queries.reserve(query.queries.size());
  field_schemas.reserve(query.queries.size());

  for (const auto &sub : query.queries) {
    const auto &target = sub.target_;
    auto field_ptr = schema_->get_field_ptr(target.field_name_);
    if (!field_ptr) {
      return tl::make_unexpected(Status::InvalidArgument(
          "Invalid query: field ", target.field_name_, " not found"));
    }
    auto *field_schema = field_ptr.get();

    bool need_sanitize = false;
    auto s = target.validate(field_schema, &need_sanitize);
    CHECK_RETURN_STATUS_EXPECTED(s);

    SearchQuery sq;
    sq.target_ = target;
    sq.topk_ = sub.num_candidates_;
    sq.filter_ = query.filter;
    sq.include_vector_ = query.include_vector;
    sq.include_doc_id_ = query.include_doc_id_;
    sq.output_fields_ = query.output_fields;

    if (need_sanitize) {
      auto ss = sanitize_sparse_vector(sq.target_, field_schema);
      CHECK_RETURN_STATUS_EXPECTED(ss);
    }
    pending_queries.push_back(std::move(sq));
    field_schemas.push_back(std::move(field_ptr));
  }

  const bool hold_write_lock_for_fts =
      !options_.read_only_ &&
      std::any_of(query.queries.begin(), query.queries.end(),
                  [](const auto &sub) {
                    return sub.target_.get_fts_clause() != nullptr;
                  });
  if (!hold_write_lock_for_fts) {
    write_lock.unlock();
  }

  std::vector<DocPtrList> query_results;
  for (int attempt = 0; attempt < 2; ++attempt) {
    const bool started_without_deletions =
        !options_.read_only_ && delete_store_ && delete_store_->empty();
    auto segments = hold_write_lock_for_fts ? get_all_segments_unsafe()
                                            : get_all_segments();

    auto execute_query = [&](const SearchQuery &pending) -> Result<DocPtrList> {
      try {
        auto engine =
            sqlengine::SQLEngine::create(std::make_shared<Profiler>());
        return engine->execute(schema_, pending, segments);
      } catch (const std::bad_alloc &) {
        return tl::make_unexpected(
            Status(StatusCode::RESOURCE_EXHAUSTED, std::string{}));
      }
    };

    std::vector<Result<DocPtrList>> results(pending_queries.size());

    // Single-segment queries have no segment-level fanout; multi-segment
    // queries already use the query pool per sub-query.
    if (segments.size() == 1) {
      auto group = GlobalResource::Instance().query_thread_pool()->make_group();
      for (size_t i = 0; i < pending_queries.size(); ++i) {
        group->execute(
            [&, i]() { results[i] = execute_query(pending_queries[i]); });
      }
      group->wait_finish();
    } else {
      for (size_t i = 0; i < pending_queries.size(); ++i) {
        results[i] = execute_query(pending_queries[i]);
      }
    }

    query_results.clear();
    query_results.reserve(pending_queries.size());
    for (size_t i = 0; i < pending_queries.size(); ++i) {
      if (!results[i]) {
        return tl::make_unexpected(results[i].error());
      }
      query_results.push_back(std::move(results[i].value()));
    }

    // Execute each sub-query's validation before the empty-result fast path.
    if (segments.empty()) {
      return std::vector<DocPtrList>{};
    }

    if (attempt == 0 && started_without_deletions && !delete_store_->empty()) {
      continue;
    }
    break;
  }

  return query_results;
}

Result<GroupResults> CollectionImpl::group_by_query(
    const GroupByVectorQuery &query) const {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  if (query.group_by_field_name_.empty() || query.group_count_ == 0 ||
      query.topk_per_group_ == 0) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Invalid group_by request: group_by_field='",
        query.group_by_field_name_, "', group_count=", query.group_count_,
        ", group_topk=", query.topk_per_group_));
  }
  // Determine vector data source (zero-copy for dense, copy+sort for sparse)
  const FieldSchema *field_schema =
      schema_->get_field(query.target_.field_name_);
  bool need_sanitize = false;
  auto s = query.target_.validate(field_schema, &need_sanitize);
  CHECK_RETURN_STATUS_EXPECTED(s);

  {
    std::shared_lock write_lock(write_mtx_);
    CHECK_RETURN_STATUS_EXPECTED(check_write_state());
  }

  const GroupByVectorQuery *exec_query = &query;
  std::optional<GroupByVectorQuery> sanitized_query;
  if (need_sanitize) {
    // Sparse needs sanitization: make a mutable copy and sort indices in place.
    sanitized_query.emplace(query);
    auto ss = sanitize_sparse_vector(sanitized_query->target_, field_schema);
    CHECK_RETURN_STATUS_EXPECTED(ss);
    exec_query = &sanitized_query.value();
  }

  for (int attempt = 0; attempt < 2; ++attempt) {
    const bool started_without_deletions =
        !options_.read_only_ && delete_store_ && delete_store_->empty();
    auto segments = get_all_segments();
    // Keep FTS capability checks and group-by schema validation consistent on
    // empty collections.
    if (segments.empty() && !exec_query->target_.get_fts_clause()) {
      auto group_field = sqlengine::QueryAnalyzer::validate_group_by_field(
          *schema_, exec_query->group_by_field_name_);
      if (!group_field) {
        return tl::make_unexpected(group_field.error());
      }
      return GroupResults();
    }

    auto result = sql_engine_->execute_group_by(schema_, *exec_query, segments);
    if (attempt == 0 && result.has_value() && started_without_deletions &&
        !delete_store_->empty()) {
      continue;
    }
    return result;
  }
  return tl::make_unexpected(
      Status::InternalError("GroupBy query execution failed"));
}

Result<DocPtrMap> CollectionImpl::fetch(
    const std::vector<std::string> &pks,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) const try {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  std::shared_lock write_lock(write_mtx_);
  CHECK_RETURN_STATUS_EXPECTED(check_write_state());
  auto segments = get_all_segments_unsafe();
  // Resolve IDs and owning segments at one publication point. Replacements
  // append a new row, so these immutable old IDs can be fetched afterwards.
  DocPtrMap results;
  if (!include_vector && pks.size() > 1) {
    struct Batch {
      Segment::Ptr segment;
      std::vector<uint64_t> ids;
      std::vector<Doc::Ptr *> output;
    };
    std::vector<Batch> batches;
    std::unordered_map<Segment *, size_t> batch_index;
    std::vector<DocPtrMap::value_type *> entries;
    entries.reserve(pks.size());
    for (const auto &pk : pks) {
      auto [output, inserted] = results.emplace(pk, nullptr);
      if (!inserted) {
        continue;
      }
      entries.push_back(&*output);
    }
    // The usual all-distinct batch can use the caller's keys directly. Only
    // duplicate inputs need a compact key vector, in first-occurrence order.
    std::vector<std::string> unique_keys;
    const auto *lookup_keys = &pks;
    if (entries.size() != pks.size()) {
      unique_keys.reserve(entries.size());
      for (const auto *entry : entries) {
        unique_keys.push_back(entry->first);
      }
      lookup_keys = &unique_keys;
    }
    std::vector<uint64_t> doc_ids;
    auto status = id_map_->multi_get(*lookup_keys, &doc_ids);
    CHECK_RETURN_STATUS_EXPECTED(status);
    for (size_t i = 0; i < entries.size(); ++i) {
      const uint64_t doc_id = doc_ids[i];
      if (doc_id == INVALID_DOC_ID || delete_store_->is_deleted(doc_id)) {
        continue;
      }
      auto segment = find_segment_by_doc_id(doc_id, segments);
      if (!segment) {
        LOG_WARN("doc_id: %zu segment not found", (size_t)doc_id);
        continue;
      }
      auto [index, new_batch] =
          batch_index.emplace(segment.get(), batches.size());
      if (new_batch) {
        batches.push_back(Batch{segment, {}, {}});
      }
      auto &batch = batches[index->second];
      batch.ids.push_back(doc_id);
      // unordered_map rehash preserves references to its mapped values.
      batch.output.push_back(&entries[i]->second);
    }
    write_lock.unlock();
    for (auto &batch : batches) {
      auto docs_res =
          batch.segment->fetch_batch_result(batch.ids, output_fields, false);
      if (!docs_res.has_value()) {
        return tl::make_unexpected(docs_res.error());
      }
      auto &docs = docs_res.value();
      for (size_t row = 0; row < batch.ids.size(); ++row) {
        *batch.output[row] = std::move(docs[row]);
      }
    }
    return results;
  }

  std::vector<std::pair<Segment::Ptr, uint64_t>> resolved;
  resolved.reserve(pks.size());
  for (const auto &pk : pks) {
    uint64_t doc_id;
    auto status = id_map_->get(pk, &doc_id);
    CHECK_RETURN_STATUS_EXPECTED(status);
    Segment::Ptr segment;
    if (doc_id != INVALID_DOC_ID && !delete_store_->is_deleted(doc_id)) {
      segment = find_segment_by_doc_id(doc_id, segments);
      if (!segment) {
        LOG_WARN("doc_id: %zu segment not found", (size_t)doc_id);
      }
    }
    resolved.emplace_back(std::move(segment), doc_id);
  }
  write_lock.unlock();
  for (size_t i = 0; i < pks.size(); ++i) {
    auto &[segment, doc_id] = resolved[i];
    if (!segment) {
      results.emplace(pks[i], nullptr);
      continue;
    }
    auto doc_res =
        segment->fetch_doc_result(doc_id, output_fields, include_vector);
    if (!doc_res.has_value()) {
      return tl::make_unexpected(doc_res.error());
    }
    results.emplace(pks[i], std::move(doc_res.value()));
  }
  return results;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Insufficient memory to fetch documents"));
}

Result<std::string> CollectionImpl::debug_get_hnsw_storage_mode(
    const std::string &column_name) const {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  // Try all segments (including the writing one). The first segment that has
  // a fully-built HNSW index wins; if only a building segment exists we still
  // surface its current storage mode so that tests can observe the entity
  // type right after open().
  auto segments = get_all_segments();

  for (const auto &segment : segments) {
    if (!segment) {
      continue;
    }
    auto indexers = segment->get_vector_indexer(column_name);
    for (const auto &indexer : indexers) {
      if (!indexer) {
        continue;
      }
      auto index = indexer->debug_get_index();
      if (!index) {
        continue;
      }
      auto *hnsw_index = dynamic_cast<core_interface::HNSWIndex *>(index.get());
      if (!hnsw_index) {
        return tl::make_unexpected(Status::InvalidArgument(
            "Column '", column_name,
            "' does not have an HNSW index (or index is sparse)"));
      }
      auto mode = hnsw_index->storage_mode();
      if (mode.empty()) {
        // streamer not initialized yet; skip and look at other segments
        continue;
      }
      return mode;
    }
  }

  return tl::make_unexpected(
      Status::NotFound("No HNSW index found for column '", column_name, "'"));
}

Status CollectionImpl::recovery(
    const std::function<void(uint64_t)> &on_replayed) {
  if (!FileHelper::DirectoryExists(path_.c_str())) {
    return Status::InvalidArgument("collection path{", path_, "} not exist.");
  }

  // get lock file
  auto s = acquire_file_lock(false);
  CHECK_RETURN_STATUS(s);

  // recovery version first
  auto version_manager = VersionManager::Recovery(path_);
  if (!version_manager.has_value()) {
    return version_manager.error();
  }

  version_manager_ = version_manager.value();
  const auto v = version_manager_->get_current_version();
  s = v.validate_for_recovery();
  if (!s.ok()) {
    return Status::InternalError("Invalid collection manifest: ", path_, ", ",
                                 s.message());
  }

  version_manager_->select_fts_runs(v.use_fts_runs());
  schema_ = std::make_shared<CollectionSchema>(v.schema());
  options_.enable_mmap_ = v.enable_mmap();
  // Recover the ID map and delete store before opening their segments.
  s = recover_idmap_and_delete_store(v);
  CHECK_RETURN_STATUS(s);

  // recover persist segments
  segment_manager_ = std::make_shared<SegmentManager>();
  const auto segment_metas = v.persisted_segment_metas();

  // Only writable recovery holds the exclusive lock. Segment::Open reserves
  // IDs for files still on disk, so retire unpublished sealed indexes first.
  // Orphan directories and FTS scratch files wait for WAL validation.
  if (!options_.read_only_) {
    for (const auto &meta : segment_metas) {
      cleanup_unpublished_indexes(*meta);
    }
  }

  SegmentOptions seg_options;
  seg_options.read_only_ = true;
  seg_options.enable_mmap_ = options_.enable_mmap_;
  for (size_t i = 0; i < segment_metas.size(); ++i) {
    auto segment = Segment::Open(path_, *schema_, *segment_metas[i], id_map_,
                                 delete_store_, version_manager_, seg_options);
    if (!segment) {
      return segment.error();
    }

    segment_manager_->add_segment(segment.value());
  }

  seg_options.read_only_ = options_.read_only_;
  seg_options.max_buffer_size_ = options_.max_buffer_size_;
  seg_options.wal_sync_interval_ms_ = options_.wal_sync_interval_ms_;

  Segment::WalReplayHooks hooks;
  hooks.after_record = on_replayed;
  if (!options_.read_only_) {
    hooks.before_replay = [&] { reclaim_before_wal_replay(v); };
  }

  // recover writing segment
  auto writing_segment =
      Segment::Open(path_, *schema_, *v.writing_segment_meta(), id_map_,
                    delete_store_, version_manager_, seg_options, hooks);
  if (!writing_segment) {
    return writing_segment.error();
  }

  writing_segment_ = writing_segment.value();
  segment_id_allocator_.store(v.next_segment_id());

  // Finish an interrupted segment switch whose dump() already persisted a seal
  // marker on the writer before the switch manifest was saved.
  if (!options_.read_only_ && writing_segment_->requires_writer_switch()) {
    s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }

  return Status::OK();
}

Status CollectionImpl::recover_idmap_and_delete_store(const Version &v) {
  // idmap
  std::string idmap_path =
      FileHelper::MakeFilePath(path_, FileID::ID_FILE, v.id_map_path_suffix());
  auto id_map = std::make_shared<IDMap>(schema_->name());
  const auto status = id_map->open(idmap_path, false, options_.read_only_);
  if (!status.ok()) {
    return Status::InternalError("recovery idmap failed, path: ", idmap_path,
                                 ", reason: ", GetDefaultMessage(status.code()),
                                 ": ", status.message());
  }
  id_map_ = std::move(id_map);

  // delete store
  std::string delete_store_path = FileHelper::MakeFilePath(
      path_, FileID::DELETE_FILE, v.delete_snapshot_path_suffix());
  delete_store_ =
      DeleteStore::CreateAndLoad(schema_->name(), delete_store_path);
  if (!delete_store_) {
    return Status::InternalError("recovery delete store failed, path: ",
                                 delete_store_path);
  }

  return Status::OK();
}

void CollectionImpl::reclaim_before_wal_replay(const Version &version) {
  // The exclusive collection lock is held. The committed segments and WAL
  // have been validated and replay has not started any encoder jobs.
  auto clear_scratch = [&](const auto &meta) {
    auto status = fts::FtsTempDirectory::RemoveAbandoned(
        FileHelper::MakeSegmentPath(path_, meta->id()));
    if (!status.ok()) {
      LOG_WARN("Recovery deferred private FTS scratch cleanup: %s",
               status.message().c_str());
    }
  };
  for (const auto &meta : version.persisted_segment_metas()) {
    clear_scratch(meta);
  }
  clear_scratch(version.writing_segment_meta());

  cleanup_orphan_segment_dirs(version);
  auto cleanup = version_manager_->reclaim_unreferenced_files();
  if (!cleanup.ok()) {
    LOG_WARN("Recovery deferred unreferenced FTS files: %s",
             cleanup.message().c_str());
  }
}

// Called only for persisted segments under exclusive collection ownership, with
// no concurrent maintenance. The active writer can own unmanifested blocks.
void CollectionImpl::cleanup_unpublished_indexes(const SegmentMeta &segment) {
  namespace fs = std::filesystem;
  const auto dir = FileHelper::MakeSegmentPath(path_, segment.id());
  const auto path = ailego::FileHelper::PathFromUtf8(dir);
  std::error_code ec;
  auto status = fs::symlink_status(path, ec);
  if (!ec && !fs::is_directory(status)) return;

  std::unordered_multimap<BlockID, fs::path> referenced;
  for (const auto &block : segment.persisted_blocks()) {
    const bool quantized = block.type() == BlockType::VECTOR_INDEX_QUANTIZE;
    if (!quantized && block.type() != BlockType::VECTOR_INDEX) continue;
    for (const auto &column : block.columns()) {
      auto file =
          quantized
              ? FileHelper::MakeQuantizeVectorIndexPath(dir, column, block.id())
              : FileHelper::MakeVectorIndexPath(dir, column, block.id());
      referenced.emplace(block.id(), ailego::FileHelper::PathFromUtf8(file));
    }
  }

  std::vector<fs::path> orphans;
  if (!ec) {
    for (fs::directory_iterator it(path, ec), end; !ec && it != end;
         it.increment(ec)) {
      const auto &file = it->path();
      const auto name = file.filename();
      BlockID id;
      if (!segment_detail::ParseVectorBlockFile(name, *schema_, &id)) continue;
      const auto file_status = it->symlink_status(ec);
      if (ec) break;
      if (!fs::is_regular_file(file_status)) continue;
      const auto range = referenced.equal_range(id);
      // The same published file can have a different spelling on a
      // case-insensitive filesystem. Fail closed if its identity is unknown.
      const bool published =
          std::any_of(range.first, range.second, [&](const auto &entry) {
            return entry.second.filename() == name ||
                   fs::equivalent(entry.second, file, ec) || ec;
          });
      if (ec) break;
      if (!published) orphans.push_back(file);
    }
  }
  if (ec) {
    LOG_WARN("Failed to scan persisted segment for unpublished indexes: %s: %s",
             dir.c_str(), ec.message().c_str());
    return;
  }

  for (const auto &file : orphans) {
    const auto orphan_path = ailego::FileHelper::PathToUtf8(file);
    auto owner =
        version_manager_->fts_retirement()->track(orphan_path, false, true);
    owner->retire_from_disk();
  }
  version_manager_->fts_retirement()->retry();
}

// Removes segment directories that `version` does not reference: numeric
// directories absent from the persisted set and the writing segment, plus
// `<id>.tmp` compact outputs that were never renamed. Best-effort: a
// directory that cannot be removed is only logged, since it is no worse
// than the leftover itself. Must be called with the exclusive collection
// file lock held.
void CollectionImpl::cleanup_orphan_segment_dirs(const Version &version) {
  std::unordered_set<SegmentID> referenced_ids;
  for (auto &meta : version.persisted_segment_metas()) {
    referenced_ids.insert(meta->id());
  }
  if (version.writing_segment_meta()) {
    referenced_ids.insert(version.writing_segment_meta()->id());
  }

  // Collect candidates first and remove them after the scan: deleting an
  // entry while iterating a directory is implementation-defined, and this
  // matches the CleanupDirectory precedent.
  std::vector<std::string> orphan_names;
  std::error_code ec;
  std::filesystem::directory_iterator it(
      ailego::FileHelper::PathFromUtf8(path_), ec);
  std::filesystem::directory_iterator end;
  while (!ec && it != end) {
    std::error_code entry_ec;
    const auto entry_status = it->symlink_status(entry_ec);
    if (!entry_ec && std::filesystem::is_directory(entry_status)) {
      const std::string name =
          ailego::FileHelper::PathToUtf8(it->path().filename());

      std::string stem = name;
      bool is_tmp = false;
      if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
        stem = name.substr(0, name.size() - 4);
        is_tmp = true;
      }

      SegmentID segment_id = 0;
      if (segment_detail::ParseStorageId(stem, &segment_id) &&
          (is_tmp || referenced_ids.count(segment_id) == 0)) {
        orphan_names.push_back(name);
      }
    }
    it.increment(ec);
  }
  if (ec) {
    LOG_WARN("Failed to list collection directory for orphan cleanup: %s",
             ec.message().c_str());
    return;
  }

  for (const auto &name : orphan_names) {
    auto orphan_path = ailego::FileHelper::PathJoin(path_, name);
    auto owner =
        version_manager_->fts_retirement()->track(orphan_path, true, true);
    owner->retire_from_disk();
    LOG_WARN("Recovery retired unreferenced segment directory: path=%s",
             orphan_path.c_str());
  }
}

Status CollectionImpl::create() {
  // check path
  if (path_.empty()) {
    return Status::InvalidArgument("path validate failed: path is empty");
  }
  if (!FileHelper::PathSimpleValidation(path_)) {
    return Status::InvalidArgument("path validate failed: path[", path_,
                                   "] is not a valid path");
  }
  if (ailego::FileHelper::IsExist(path_.c_str())) {
    return Status::InvalidArgument("path validate failed: path[", path_,
                                   "] exists, create expects a path that does "
                                   "not exist");
  }

  // check schema
  auto s = schema_->validate();
  CHECK_RETURN_STATUS(s);
  // Admit the actual writing schema before creating storage, and keep its
  // leases through construction of the initial segment.
  s = init_version_manager();
  CHECK_RETURN_STATUS(s);
  fts::FtsWritingSchema::Ptr analysis;
  if (create_fts_runs_ && schema_->has_fts_field()) {
    s = admit_fts_schema(schema_->fts_fields(), &analysis);
    CHECK_RETURN_STATUS(s);
  }

  if (!ailego::FileHelper::MakePath(path_.c_str())) {
    return Status::InvalidArgument(
        "create collection path failed: ", path_,
        ", error: ", ailego::FileHelper::GetLastErrorString());
  }

  // init lock file
  s = acquire_file_lock(true);
  CHECK_RETURN_STATUS(s);

  // init idmap & delete store
  s = create_idmap_and_delete_store();
  CHECK_RETURN_STATUS(s);

  const bool use_runs = create_fts_runs_ && schema_->has_fts_field();
  version_manager_->select_fts_runs(use_runs);

  // create segment
  s = init_writing_segment();
  CHECK_RETURN_STATUS(s);

  // init version
  Version version;
  version.set_schema(*schema_);
  version.set_prefer_sealed_fts(create_fts_runs_);
  version.set_enable_mmap(options_.enable_mmap_);
  version.reset_writing_segment_meta(writing_segment_->meta());
  version.set_id_map_path_suffix(0);
  version.set_delete_snapshot_path_suffix(0);
  version.set_next_segment_id(1);

  version.set_use_fts_runs(use_runs);
  s = version_manager_->checkpoint(version);
  CHECK_RETURN_STATUS(s);

  segment_id_allocator_.store(1);
  segment_manager_ = std::make_unique<SegmentManager>();

  return Status::OK();
}

Status CollectionImpl::create_idmap_and_delete_store() {
  // idmap
  std::string idmap_path = FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0);
  id_map_ = IDMap::CreateAndOpen(schema_->name(), idmap_path, true,
                                 options_.read_only_);
  if (!id_map_) {
    return Status::InternalError("create id map failed, path: ", idmap_path);
  }

  std::string delete_store_path =
      FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0);
  delete_store_ = std::make_shared<DeleteStore>(schema_->name());
  // Publish the empty snapshot before the initial manifest can reference it.
  return delete_store_->create_initial_snapshot(delete_store_path);
}

Status CollectionImpl::init_version_manager() {
  // use empty version to init version manager
  auto version_manager = VersionManager::Create(path_, Version{});
  if (!version_manager.has_value()) {
    return version_manager.error();
  }

  version_manager_ = version_manager.value();
  return Status::OK();
}

Status CollectionImpl::init_writing_segment() {
  SegmentOptions options;
  options.enable_mmap_ = options_.enable_mmap_;
  options.max_buffer_size_ = options_.max_buffer_size_;
  options.wal_sync_interval_ms_ = options_.wal_sync_interval_ms_;
  options.read_only_ = options_.read_only_;

  auto writing_segment = Segment::CreateAndOpen(
      path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_, options);

  if (!writing_segment) {
    return writing_segment.error();
  }

  writing_segment_ = writing_segment.value();

  return Status::OK();
}

Status CollectionImpl::acquire_file_lock(bool create) {
  std::string lock_file_path = ailego::FileHelper::PathJoin(path_, "LOCK");

  if (create) {
    if (!lock_file_.create(lock_file_path.c_str(), 0)) {
      return Status::InternalError("Can't create lock file: ", lock_file_path);
    }
  } else {
    if (!lock_file_.open(lock_file_path.c_str(), options_.read_only_)) {
      return Status::InternalError("Can't open lock file: ", lock_file_path);
    }
  }

  if (options_.read_only_) {
    if (!ailego::FileLock::TryLockShared(lock_file_.native_handle())) {
      return Status::InternalError("Can't lock read-only collection: ",
                                   lock_file_path);
    }
  } else {
    if (!ailego::FileLock::TryLock(lock_file_.native_handle())) {
      return Status::InternalError("Can't lock read-write collection: ",
                                   lock_file_path);
    }
  }

  return Status::OK();
}

Segment::Ptr CollectionImpl::find_segment_by_doc_id(
    uint64_t doc_id, const std::vector<Segment::Ptr> &segments) const {
  size_t left = 0;
  size_t right = segments.size();

  while (left < right) {
    size_t mid = left + (right - left) / 2;
    uint64_t min_id = 0;
    uint64_t max_id = 0;
    segments[mid]->doc_id_range(&min_id, &max_id);

    if (doc_id < min_id) {
      right = mid;
    } else if (doc_id > max_id) {
      left = mid + 1;
    } else {
      return segments[mid];
    }
  }

  return nullptr;
}

std::vector<Segment::Ptr> CollectionImpl::get_all_segments() const {
  std::shared_lock write_lock(write_mtx_);
  return get_all_segments_unsafe();
}

std::vector<Segment::Ptr> CollectionImpl::get_all_segments_unsafe() const {
  std::vector<Segment::Ptr> segments = get_all_persist_segments();
  if (writing_segment_->doc_count() > 0) {
    segments.push_back(writing_segment_);
  }
  return segments;
}

std::vector<Segment::Ptr> CollectionImpl::get_all_persist_segments() const {
  return segment_manager_->get_segments();
}

namespace internal {

namespace {
// The binding layer only holds a Collection reference and cannot see
// CollectionImpl, so recover the concrete type here. CollectionImpl is the sole
// Collection implementation; the dynamic_cast is negligible next to a query and
// safer than assuming the concrete type. Should a decorator/proxy Collection
// ever appear, this returns NotSupported at runtime instead of misbehaving.
template <typename Query>
Result<QueryResultSnapshot> query_result_snapshot_dispatch(
    const Collection &collection, const Query &query) {
  const auto *impl = dynamic_cast<const CollectionImpl *>(&collection);
  if (impl == nullptr) {
    return tl::make_unexpected(
        Status::NotSupported("Unsupported Collection implementation"));
  }
  return impl->query_result_snapshot_impl(query);
}
}  // namespace

Result<QueryResultSnapshot> query_result_snapshot(const Collection &collection,
                                                  const SearchQuery &query) {
  return query_result_snapshot_dispatch(collection, query);
}

Result<QueryResultSnapshot> query_result_snapshot(const Collection &collection,
                                                  const MultiQuery &query) {
  return query_result_snapshot_dispatch(collection, query);
}

}  // namespace internal

Result<std::vector<std::string>> CollectionImpl::build_iterator_columns(
    const IteratorOptions &options) const {
  std::vector<std::string> columns;
  columns.push_back(GLOBAL_DOC_ID);
  columns.push_back(USER_ID);
  if (options.include_vector_) {
    // Segment-local row id used to fetch vectors from the indexer (robust
    // against non-contiguous g_doc_ids in compacted segments).
    columns.push_back(LOCAL_ROW_ID);
  }

  const auto &output_fields = options.output_fields_;
  if (!output_fields.has_value()) {
    for (const auto &field : schema_->forward_fields()) {
      columns.push_back(field->name());
    }
  } else {
    // Reject unknown, non-scalar and duplicate names so callers get an error
    // instead of a silently dropped field.
    const auto &requested = *output_fields;
    std::unordered_set<std::string> seen;
    for (const auto &name : requested) {
      const auto *field = schema_->get_forward_field(name);
      if (field == nullptr) {
        return tl::make_unexpected(Status::InvalidArgument(
            "output_fields contains unknown or non-scalar field: ", name));
      }
      if (!seen.insert(name).second) {
        return tl::make_unexpected(Status::InvalidArgument(
            "output_fields contains duplicate field: ", name));
      }
      columns.push_back(field->name());
    }
  }

  return columns;
}

Result<std::unique_ptr<DocIterator::Impl>> CollectionImpl::prepare_iterate(
    const IteratorOptions &options) {
  // Caller holds schema_handle_mtx_ exclusively. The snapshot below
  // isolates concurrent writes and deletes (which the iterator count does
  // not block) by fixing segments and cloning the delete store under
  // write_mtx_.
  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  auto impl = std::make_unique<DocIterator::Impl>();
  impl->schema = schema_;
  impl->include_vector = options.include_vector_;

  // Reject invalid iterator options before freezing the writer.
  auto columns = build_iterator_columns(options);
  if (!columns) {
    return tl::make_unexpected(columns.error());
  }
  impl->iterator_columns = std::move(columns.value());

  {
    std::lock_guard write_lock(write_mtx_);

    CHECK_RETURN_STATUS_EXPECTED(check_write_state());
    if (options_.read_only_) {
      // No flushing on read-only collections; include the writing segment
      // (SegmentImpl::scan reads its in-memory block), which is stable since
      // no concurrent writes exist.
      impl->segments = get_all_segments_unsafe();
    } else {
      // Freeze the writer to protect the snapshot from concurrent writes.
      // has_record() also covers delete-only segments.
      auto s = freeze_writer_for_maintenance();
      CHECK_RETURN_STATUS_EXPECTED(s);
      impl->segments = get_all_persist_segments();
    }

    impl->delete_store = delete_store_->clone();
  }

  impl->filter = impl->delete_store->make_filter();
  return impl;
}

Result<DocIterator::Ptr> CollectionImpl::create_iterator(
    const IteratorOptions &options) {
  // Iterators and maintenance operations are mutually exclusive (see the
  // contract in collection.h); fail fast instead of blocking here.
  std::shared_lock maintenance_lock(maintenance_mtx_, std::try_to_lock);
  if (!maintenance_lock.owns_lock()) {
    return tl::make_unexpected(Status::FailedPrecondition(
        "create_iterator is not allowed while a maintenance operation "
        "(optimize, schema DDL, close or destroy) is running; "
        "retry later"));
  }

  std::unique_lock schema_lock(schema_handle_mtx_);

  auto impl_result = prepare_iterate(options);
  if (!impl_result) {
    return tl::make_unexpected(impl_result.error());
  }
  auto impl = std::move(impl_result.value());
  // Assign before incrementing: the assignment can throw (std::function
  // heap allocation), and a count bump without a working release_slot
  // would never drain.
  impl->release_slot = [this] { decrement_active_iterators(); };
  ++active_iterators_;

  return std::make_shared<DocIterator>(std::move(impl));
}

void CollectionImpl::decrement_active_iterators() {
  std::unique_lock lock(schema_handle_mtx_);
  --active_iterators_;
  if (active_iterators_ == 0) {
    iterator_cv_.notify_all();
  }
}

}  // namespace zvec
