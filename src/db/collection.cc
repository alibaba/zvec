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
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>
#include <ailego/io/file_lock.h>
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
#include "db/common/status_helper.h"
#include "db/common/typedef.h"
#include "db/common/utils.h"
#include "db/doc_iterator_internal.h"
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

namespace {
// Index builders hand ownership to the task only for new checkpoints. Drain
// all output handles before deleting any paths, including on early returns.
void FinishIndexTasks(const std::vector<SegmentTask::Ptr> &tasks,
                      bool published) noexcept {
  if (!published) {
    for (const auto &task : tasks) task->release_staged_index();
  }
  for (const auto &task : tasks) task->staged_index.finish(published);
}

// Own the new directory even if preparing a snapshot or version throws.
class PendingWriter {
 public:
  explicit PendingWriter(const Segment::Ptr &segment) noexcept
      : segment_(segment) {}
  PendingWriter(const PendingWriter &) = delete;
  PendingWriter &operator=(const PendingWriter &) = delete;

  ~PendingWriter() noexcept {
    if (!segment_) return;
    try {
      (void)segment_->destroy();
    } catch (...) {
      // Keep the original failure. Destruction retries directory cleanup.
    }
  }

  void published() noexcept {
    segment_.reset();
  }

 private:
  Segment::Ptr segment_;
};
}  // namespace

class CollectionImpl : public Collection {
  friend class Collection;

 public:
  explicit CollectionImpl(const std::string &path,
                          const CollectionSchema &schema);

  explicit CollectionImpl(const std::string &path);

  ~CollectionImpl() override;

 private:
  Status open(const CollectionOptions &options);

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

  // Execute a query and capture the docs together with a shared_ptr snapshot of
  // schema_, all within a single shared lock on schema_handle_mtx_. Used by the
  // internal query_result_snapshot() free functions below. Public because those
  // free functions are not members/friends, but CollectionImpl itself is not
  // exposed in any public header, so this stays internal to this .cc.
  template <typename Query>
  Result<internal::QueryResultSnapshot> query_result_snapshot_impl(
      const Query &query) const;

 private:
  // Query bodies without locking; the caller must hold schema_handle_mtx_
  // (at least shared) for the whole duration.
  Result<DocPtrList> query_unsafe(const SearchQuery &query) const;

  Result<DocPtrList> query_unsafe(const MultiQuery &query) const;

  Result<InternalIdsQueryResult> query_internal_ids_unsafe(
      const SearchQuery &query, bool return_scores,
      bool preserve_refine_order = false) const;

  Result<InternalIdsQueryResult> query_internal_ids_fallback(
      const SearchQuery &query, bool return_scores) const;

  void prepare_schema();

  Status close_internal();
  Status close_locked();
  Status close_unsafe();
  void release_resources() noexcept;

  Status flush_unsafe();

  Status create();

  Status recovery();

  // Called only during a read-only open, after all segments have recovered.
  void prepare_query_internal_ids();

  Status create_idmap_and_delete_store();

  Status recover_idmap_and_delete_store(const Version &version);

  using SegmentMetas = std::vector<SegmentMeta::Ptr>;
  void cleanup_orphan_segment_dirs(const Version &version,
                                   const SegmentMetas &metas);
  void cleanup_orphan_column_artifacts(const Version &version,
                                       const SegmentMetas &metas);

  Status acquire_file_lock(bool create = false);

  Status init_version_manager();

  Status init_writing_segment();

  bool need_switch_to_new_segment() const;

  Status switch_to_new_segment_for_writing(
      const CollectionSchema::Ptr &schema = nullptr);

  Result<SegmentManager::Ptr> stage_column_segments(
      const CollectionSchema &target) const;
  Status commit_column_segments(const CollectionSchema::Ptr &schema,
                                SegmentManager::Ptr staged);

  Status commit_schema_change_with_new_writing_segment(
      const CollectionSchema::Ptr &new_schema,
      const Segment::Ptr &old_writing_segment, Version *new_version,
      uint64_t writing_min_doc_id);

  Result<WriteResults> write_impl(std::vector<Doc> &docs, WriteMode mode);

  // Columns for Segment::scan: system columns (+ LOCAL_ROW_ID when vectors
  // are needed) plus the requested forward fields (all when nullopt).
  Result<std::vector<std::string>> build_iterator_columns(
      const IteratorOptions &options) const;

  // Builds the iterator state (schema snapshot, sealed segment list, cloned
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

  std::vector<SegmentTask::Ptr> build_compact_task(
      const CollectionSchema::Ptr &schema,
      const std::vector<Segment::Ptr> &segments, int concurrency,
      const IndexFilter::Ptr filter);

  Status execute_compact_task(std::vector<SegmentTask::Ptr> &tasks) const;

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
      const IndexParams::Ptr &index_params);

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

  Status handle_upsert(Doc &doc);

  Status handle_update(Doc &doc);

  Status handle_insert(Doc &doc);

 private:
  Status validate(const std::string &column, const FieldSchema::Ptr &schema,
                  const std::string &expression, const std::string &rename,
                  ColumnOp op);

 private:
  std::string path_;

  // A published manifest may already exist while open is still fallible.
  // This flag governs destructor flushing only, never directory ownership.
  bool initialized_{false};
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
  mutable std::shared_mutex write_mtx_;
  // Serializes maintenance operations (optimize, schema DDL, close and
  // destroy) without holding schema_handle_mtx_, so a maintenance
  // operation waiting for a running optimize never becomes a pending
  // exclusive acquirer of the schema lock (which would block new readers).
  // Iterator creators share this lock; schema_handle_mtx_ guards snapshots.
  // Lock order: maintenance -> schema -> write -> SegmentManager; never
  // acquire maintenance_mtx_ after any of the others.
  mutable std::shared_mutex maintenance_mtx_;

  std::atomic<SegmentID> segment_id_allocator_;
  std::atomic<SegmentID> tmp_segment_id_allocator_;

  // writing segment
  Segment::Ptr writing_segment_;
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
    const CollectionOptions &options) try {
  auto collection = std::make_shared<CollectionImpl>(path, schema);

  auto s = collection->open(options);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return collection;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

Result<Collection::Ptr> Collection::Open(const std::string &path,
                                         const CollectionOptions &options) try {
  auto collection = std::make_shared<CollectionImpl>(path);

  auto s = collection->open(options);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return collection;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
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
  if (destroyed_ || closed_) return;
  if (!initialized_) {
    Segment::SuppressCloseFlush(writing_segment_);
    release_resources();
    return;
  }
  try {
    (void)close_internal();
  } catch (...) {
    // Never retry publication during unwinding. Release the file lock last.
    Segment::SuppressCloseFlush(writing_segment_);
    release_resources();
  }
}

Status CollectionImpl::open(const CollectionOptions &options) try {
  options_ = options;

  if (schema_ != nullptr && options_.read_only_) {
    return Status::InvalidArgument(
        "Unable to create collection with read-only mode.");
  }

  Status s;
  if (schema_ == nullptr) {
    // recovery from disk
    s = recovery();
  } else {
    // create new collection with existing schema
    s = create();
  }

  if (!s.ok()) return s;

  if (options_.read_only_) {
    prepare_query_internal_ids();
  }

  auto profiler = std::make_shared<Profiler>();
  sql_engine_ = sqlengine::SQLEngine::create(profiler);
  initialized_ = true;
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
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
  auto release = ailego::ScopeGuard::Make([this] { release_resources(); });
  if (options_.read_only_) return Status::OK();
  if (!writing_segment_) {
    return Status::InternalError("Closing collection has no writer");
  }
  return Segment::FlushForClose(writing_segment_);
}

void CollectionImpl::release_resources() noexcept {
  sql_engine_.reset();
  query_internal_ids_fields_.clear();
  read_only_segments_.clear();
  writing_segment_.reset();
  segment_manager_.reset();
  version_manager_.reset();
  id_map_.reset();
  delete_store_.reset();
  lock_file_.close();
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

Status CollectionImpl::sync_wal() {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;
  std::shared_lock schema_lock(schema_handle_mtx_);
  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);
  Segment::Ptr segment;
  {
    std::shared_lock write_lock(write_mtx_);
    segment = writing_segment_;
  }
  if (!segment) {
    return Status::InternalError("Cannot sync WAL without a writing segment");
  }
  return segment->sync_wal();
}

Status CollectionImpl::flush_unsafe() {
  if (!writing_segment_) {
    return Status::InternalError(
        "flush writing segment failed because writing segment is nullptr");
  }
  return writing_segment_->flush();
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
  std::shared_lock<std::shared_mutex> write_lock(write_mtx_);

  auto segments = get_all_segments_unsafe();

  CollectionStats stats;
  const auto vector_fields = schema_->vector_fields();
  std::vector<uint64_t> indexed(vector_fields.size());
  if (!segments.empty()) {
    const auto filter = delete_store_->make_filter();
    for (const auto &segment : segments) {
      const auto count = segment->doc_count(filter);
      if (count == 0) continue;
      stats.doc_count += count;
      for (size_t i = 0; i < vector_fields.size(); ++i) {
        if (segment->vector_indexed(vector_fields[i]->name())) {
          indexed[i] += count;
        }
      }
    }
  }
  for (size_t i = 0; i < vector_fields.size(); ++i) {
    stats.index_completeness[vector_fields[i]->name()] =
        stats.doc_count == 0
            ? 1.0
            : static_cast<double>(indexed[i]) / stats.doc_count;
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

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("create_index"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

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

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  if (writing_segment_->has_record()) {
    s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }

  auto old_writing_segment = writing_segment_;
  std::optional<Version> snapshot;
  try {
    snapshot.emplace(version_manager_->get_current_version());
  } catch (const std::bad_alloc &) {
    return ResourceExhausted();
  }
  auto &new_version = *snapshot;
  uint64_t writing_min_doc_id, ignored;
  old_writing_segment->doc_id_range(&writing_min_doc_id, &ignored);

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
                                        index_params);
  } else {
    return Status::NotSupported(
        "create_index: index type [",
        IndexTypeCodeBook::AsString(index_params->type()),
        "] is not supported");
  }

  bool published = false;
  auto rollback = ailego::ScopeGuard::Make([&] {
    if (!published) FinishIndexTasks(tasks, false);
  });
  if (!tasks.empty()) {
    s = execute_tasks(tasks);
    CHECK_RETURN_STATUS(s);
  }

  new_version.set_schema(*new_schema);

  for (auto &task : tasks) {
    const auto &task_info = task->task_info();

    if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
      const auto &create_index_task =
          std::get<CreateVectorIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          create_index_task.output_segment_meta_);
    } else if (std::holds_alternative<CreateScalarIndexTask>(task_info)) {
      const auto &create_index_task =
          std::get<CreateScalarIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          create_index_task.output_segment_meta_);
    } else if (std::holds_alternative<CreateFtsIndexTask>(task_info)) {
      const auto &fts_task = std::get<CreateFtsIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          fts_task.output_segment_meta_);
    }
    CHECK_RETURN_STATUS(s);
  }

  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, &new_version, writing_min_doc_id);
  CHECK_RETURN_STATUS(s);

  published = true;
  FinishIndexTasks(tasks, true);

  // 4. remove old segments or block
  for (auto &task : tasks) {
    const auto &task_info = task->task_info();

    if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
      const auto &create_index_task =
          std::get<CreateVectorIndexTask>(task_info);
      s = create_index_task.input_segment_->reload_vector_index(
          *new_schema, create_index_task.output_segment_meta_,
          create_index_task.output_vector_indexers_,
          create_index_task.output_quant_vector_indexers_);
    } else if (std::holds_alternative<CreateScalarIndexTask>(task_info)) {
      const auto &create_index_task =
          std::get<CreateScalarIndexTask>(task_info);
      s = create_index_task.input_segment_->reload_scalar_index(
          *new_schema, create_index_task.output_segment_meta_,
          create_index_task.output_scalar_indexer_);
    } else if (std::holds_alternative<CreateFtsIndexTask>(task_info)) {
      const auto &fts_task = std::get<CreateFtsIndexTask>(task_info);
      s = fts_task.input_segment_->reload_fts_index(
          *new_schema, fts_task.output_segment_meta_,
          fts_task.output_fts_indexer_);
    }
    CHECK_RETURN_STATUS(s);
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
          CreateVectorIndexTask{segment, column, index_params, concurrency}));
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
        CreateScalarIndexTask{segment, {column}, index_params, concurrency}));
  }
  return tasks;
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_create_fts_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column,
    const IndexParams::Ptr &index_params) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.push_back(SegmentTask::CreateCreateFtsIndexTask(
        CreateFtsIndexTask{segment, column, index_params}));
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

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("drop_index"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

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

  if (writing_segment_->has_record()) {
    s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }

  auto old_writing_segment = writing_segment_;
  std::optional<Version> snapshot;
  try {
    snapshot.emplace(version_manager_->get_current_version());
  } catch (const std::bad_alloc &) {
    return ResourceExhausted();
  }
  auto &new_version = *snapshot;
  uint64_t writing_min_doc_id, ignored;
  old_writing_segment->doc_id_range(&writing_min_doc_id, &ignored);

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

  bool published = false;
  auto rollback = ailego::ScopeGuard::Make([&] {
    if (!published) FinishIndexTasks(tasks, false);
  });
  if (!tasks.empty()) {
    s = execute_tasks(tasks);
    CHECK_RETURN_STATUS(s);
  }

  new_version.set_schema(*new_schema);

  for (auto &task : tasks) {
    const auto &task_info = task->task_info();

    if (std::holds_alternative<DropVectorIndexTask>(task_info)) {
      const auto &drop_index_task = std::get<DropVectorIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          drop_index_task.output_segment_meta_);
    } else if (std::holds_alternative<DropScalarIndexTask>(task_info)) {
      const auto &drop_index_task = std::get<DropScalarIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          drop_index_task.output_segment_meta_);
    } else if (std::holds_alternative<DropFtsIndexTask>(task_info)) {
      const auto &fts_task = std::get<DropFtsIndexTask>(task_info);
      s = new_version.update_persisted_segment_meta(
          fts_task.output_segment_meta_);
    }
    CHECK_RETURN_STATUS(s);
  }

  s = commit_schema_change_with_new_writing_segment(
      new_schema, old_writing_segment, &new_version, writing_min_doc_id);
  CHECK_RETURN_STATUS(s);

  published = true;
  FinishIndexTasks(tasks, true);

  // 4. remove old segments or block
  for (auto &task : tasks) {
    const auto &task_info = task->task_info();

    if (std::holds_alternative<DropVectorIndexTask>(task_info)) {
      const auto &drop_index_task = std::get<DropVectorIndexTask>(task_info);
      s = drop_index_task.input_segment_->reload_vector_index(
          *new_schema, drop_index_task.output_segment_meta_,
          drop_index_task.output_vector_indexers_);
    } else if (std::holds_alternative<DropScalarIndexTask>(task_info)) {
      const auto &drop_index_task = std::get<DropScalarIndexTask>(task_info);
      s = drop_index_task.input_segment_->reload_scalar_index(
          *new_schema, drop_index_task.output_segment_meta_,
          drop_index_task.output_scalar_indexer_);
    } else if (std::holds_alternative<DropFtsIndexTask>(task_info)) {
      const auto &fts_task = std::get<DropFtsIndexTask>(task_info);
      s = fts_task.input_segment_->reload_fts_index(
          *new_schema, fts_task.output_segment_meta_,
          fts_task.output_fts_indexer_);
    }
    CHECK_RETURN_STATUS(s);
  }

  return Status::OK();
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_drop_vector_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.emplace_back(SegmentTask::CreateDropVectorIndexTask(
        DropVectorIndexTask{segment, column}));
  }
  return tasks;
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_drop_scalar_index_task(
    const std::vector<Segment::Ptr> &segments, const std::string &column) {
  std::vector<SegmentTask::Ptr> tasks;
  for (auto &segment : segments) {
    tasks.emplace_back(SegmentTask::CreateDropScalarIndexTask(
        DropScalarIndexTask(segment, {column})));
  }
  return tasks;
}

Status CollectionImpl::optimize(const OptimizeOptions &options) try {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  // Serialize against other maintenance operations for the whole optimize.
  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::vector<Segment::Ptr> persist_segments;

  // Phase 1: exclusively seal the current writing segment and snapshot
  // the persisted segment set.
  {
    std::unique_lock schema_lock(schema_handle_mtx_);
    // Nothing has been built yet, so failing fast leaves nothing to clean.
    CHECK_RETURN_STATUS(check_no_active_iterators("optimize"));
    std::lock_guard write_lock(write_mtx_);

    CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
    CHECK_CLOSED_RETURN_STATUS(closed_, false);

    if (writing_segment_->has_record()) {
      auto s = switch_to_new_segment_for_writing();
      if (!s.ok()) {
        return s;
      }
    }

    persist_segments =
        get_all_persist_segments();  // will not return writing segment
  }

  if (persist_segments.size() == 0) {
    return Status::OK();
  }

  // Phase 2: lock-free optimize. Readers and writers proceed freely.
  auto delete_store_clone = delete_store_->clone();
  auto tasks =
      build_compact_task(schema_, persist_segments, options.concurrency_,
                         delete_store_clone->make_filter());

  // Own every temporary and moved compaction directory from task launch until
  // manifest publication succeeds, so failures never accumulate orphan dirs.
  std::vector<Segment::Ptr> opened_segments;
  std::vector<std::string> moved_dirs;
  moved_dirs.reserve(tasks.size());
  bool published = false;
  auto cleanup_unpublished = [&]() {
    opened_segments.clear();
    for (auto &dir : moved_dirs) {
      FileHelper::RemoveDirectory(dir);
    }
    moved_dirs.clear();
    for (const auto &task : tasks) {
      const auto &task_info = task->task_info();
      if (std::holds_alternative<CompactTask>(task_info)) {
        const auto &compact_task = std::get<CompactTask>(task_info);
        auto tmp_segment_path = FileHelper::MakeTempSegmentPath(
            path_, compact_task.output_segment_id_);
        if (FileHelper::DirectoryExists(tmp_segment_path)) {
          FileHelper::RemoveDirectory(tmp_segment_path);
        }
      } else if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
        const auto &create_index_task =
            std::get<CreateVectorIndexTask>(task_info);
        for (const auto &[_, indexer] :
             create_index_task.output_vector_indexers_) {
          if (indexer) {
            (void)indexer->destroy();
          }
        }
        for (const auto &[_, indexer] :
             create_index_task.output_quant_vector_indexers_) {
          if (indexer) {
            (void)indexer->destroy();
          }
        }
      }
    }
  };
  auto rollback_unpublished = ailego::ScopeGuard::Make([&]() {
    if (published) {
      return;
    }
    try {
      cleanup_unpublished();
    } catch (...) {
      // Never allow cleanup to throw out of a ScopeGuard destructor.
    }
  });

  auto s = execute_compact_task(tasks);
  CHECK_RETURN_STATUS(s);

  // End of phase 2 (still lock-free): move built tmp segments to their
  // final paths and open them before the manifest is persisted, so a
  // failure aborts cleanly without a version/disk mismatch.
  for (const auto &task : tasks) {
    const auto &task_info = task->task_info();
    if (!std::holds_alternative<CompactTask>(task_info)) {
      continue;
    }
    const auto &compact_task = std::get<CompactTask>(task_info);
    if (!compact_task.output_segment_meta_) {
      continue;
    }

    auto tmp_segment_path =
        FileHelper::MakeTempSegmentPath(path_, compact_task.output_segment_id_);
    auto new_segment_id = allocate_segment_id();
    auto new_segment_path = FileHelper::MakeSegmentPath(path_, new_segment_id);

    if (!FileHelper::MoveDirectory(tmp_segment_path, new_segment_path)) {
      return Status::InternalError("move segment directory failed");
    }
    moved_dirs.push_back(std::move(new_segment_path));
    compact_task.output_segment_meta_->set_id(new_segment_id);

    auto new_segment =
        Segment::Open(path_, *schema_, *compact_task.output_segment_meta_,
                      id_map_, delete_store_, version_manager_,
                      SegmentOptions{true, options_.enable_mmap_});
    if (!new_segment.has_value()) {
      return new_segment.error();
    }
    opened_segments.push_back(new_segment.value());
  }

  // Prepare complete replacement generations while writes are excluded.
  // A writer may have switched segments during compaction, so start with
  // the current version and manager, not the phase-one snapshot.
  std::vector<Segment::Ptr> retired_segments;
  std::vector<VectorColumnIndexer::Ptr> retired_indexers;
  {
    std::unique_lock schema_lock(schema_handle_mtx_);
    std::lock_guard write_lock(write_mtx_);
    auto new_version = version_manager_->get_current_version();
    std::vector<SegmentID> remove;
    for (const auto &task : tasks) {
      const auto &info = task->task_info();
      if (const auto *compact = std::get_if<CompactTask>(&info)) {
        if (compact->output_segment_meta_) {
          s = new_version.add_persisted_segment_meta(
              compact->output_segment_meta_);
          CHECK_RETURN_STATUS(s);
          new_version.set_next_segment_id(segment_id_allocator_.load());
        }
        for (const auto &input : compact->input_segments_) {
          s = new_version.remove_persisted_segment_meta(input->id());
          CHECK_RETURN_STATUS(s);
          remove.push_back(input->id());
          retired_segments.push_back(input);
        }
      } else if (const auto *build =
                     std::get_if<CreateVectorIndexTask>(&info)) {
        if (build->output_vector_indexers_.empty() &&
            build->output_quant_vector_indexers_.empty()) {
          continue;
        }
        s = new_version.update_persisted_segment_meta(
            build->output_segment_meta_);
        CHECK_RETURN_STATUS(s);
        remove.push_back(build->input_segment_->id());
        opened_segments.push_back(
            Segment::PrepareVectorReload(*build, *schema_, retired_indexers));
      }
    }

    auto prepared = segment_manager_->prepare_update(opened_segments, remove);
    if (!prepared) return prepared.error();
    s = version_manager_->publish(std::move(new_version));
    CHECK_RETURN_STATUS(s);
    published = true;
    segment_manager_->commit_update(std::move(*prepared));
  }

  // Only compacted inputs own obsolete directories. Vector replacements
  // share their segment directory and all unchanged files with the source.
  const auto retire = [](const auto &resource) noexcept {
    try {
      auto status = resource->destroy();
      if (!status.ok()) {
        LOG_WARN("Failed to retire compacted resource: %s",
                 status.message().c_str());
      }
    } catch (...) {
      // The published generation is already serving queries.
    }
  };
  for (const auto &segment : retired_segments) retire(segment);
  for (const auto &indexer : retired_indexers) retire(indexer);
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

std::vector<SegmentTask::Ptr> CollectionImpl::build_compact_task(
    const CollectionSchema::Ptr &schema,
    const std::vector<Segment::Ptr> &segments, int concurrency,
    const IndexFilter::Ptr filter) {
  std::vector<SegmentTask::Ptr> tasks;
  if (segments.empty()) return tasks;

  size_t current_physical_doc_count = 0;
  size_t current_live_doc_count = 0;
  for (auto &segment : segments) {
    current_physical_doc_count += segment->doc_count();
    current_live_doc_count += segment->doc_count(filter);
  }
  const bool purge_deleted_docs =
      current_live_doc_count <
      current_physical_doc_count * (1 - COMPACT_DELETE_RATIO_THRESHOLD);

  auto max_doc_count_per_segment = schema->max_doc_count_per_segment();

  std::vector<Segment::Ptr> current_group;
  current_physical_doc_count = 0;
  current_live_doc_count = 0;

  for (const auto &seg : segments) {
    const auto seg_physical_doc_count = seg->doc_count();
    const auto seg_live_doc_count = seg->doc_count(filter);

    if (!current_group.empty()) {
      SegmentTask::Ptr task;
      bool skip_task{false};
      if (purge_deleted_docs) {
        if (current_live_doc_count + seg_live_doc_count >
            max_doc_count_per_segment) {
          // Compaction physically removes deleted rows.
          task = SegmentTask::CreateCompactTask(
              CompactTask{path_, schema, current_group,
                          allocate_segment_id_for_tmp_segment(), filter,
                          !options_.enable_mmap_, concurrency});
        }
      } else {
        if (current_physical_doc_count + seg_physical_doc_count >
            max_doc_count_per_segment) {
          if (current_group.size() == 1) {
            task =
                SegmentTask::CreateCreateVectorIndexTask(CreateVectorIndexTask{
                    current_group[0], "", nullptr, concurrency});
            skip_task = current_group[0]->all_vector_index_ready();
          } else {
            // Merge segments while preserving deleted rows.
            task = SegmentTask::CreateCompactTask(
                CompactTask{path_, schema, current_group,
                            allocate_segment_id_for_tmp_segment(), nullptr,
                            !options_.enable_mmap_, concurrency});
          }
        }
      }

      if (task) {
        current_group.clear();
        current_physical_doc_count = 0;
        current_live_doc_count = 0;
        if (!skip_task) {
          tasks.push_back(task);
        }
      }
    }

    current_group.push_back(seg);
    current_physical_doc_count += seg_physical_doc_count;
    current_live_doc_count += seg_live_doc_count;
  }

  if (current_group.size() > 0) {
    SegmentTask::Ptr task;
    if (current_group.size() == 1 && !purge_deleted_docs) {
      task = SegmentTask::CreateCreateVectorIndexTask(
          CreateVectorIndexTask{current_group[0], "", nullptr, concurrency});
    } else {
      task = SegmentTask::CreateCompactTask(CompactTask{
          path_, schema, current_group, allocate_segment_id_for_tmp_segment(),
          purge_deleted_docs ? filter : nullptr, !options_.enable_mmap_,
          concurrency});
    }
    tasks.push_back(task);
  }

  return tasks;
}

Status CollectionImpl::execute_compact_task(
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
                                  const AddColumnOptions &options) try {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("add_column"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

  auto field_copy =
      column_schema ? std::make_shared<FieldSchema>(*column_schema) : nullptr;
  auto s = validate("", field_copy, expression, "", ColumnOp::ADD);
  CHECK_RETURN_STATUS(s);

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  s = new_schema->add_field(field_copy);
  CHECK_RETURN_STATUS(s);

  if (writing_segment_->has_record()) {
    s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }

  auto staged = stage_column_segments(*new_schema);
  if (!staged) return staged.error();
  s = (*staged)->add_column(field_copy, expression, options.concurrency_);
  CHECK_RETURN_STATUS(s);
  return commit_column_segments(new_schema, std::move(*staged));
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status CollectionImpl::drop_column(const std::string &column_name) try {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("drop_column"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

  // validate
  auto s = validate(column_name, nullptr, "", "", ColumnOp::DROP);
  CHECK_RETURN_STATUS(s);

  // forbidden writing until index is ready
  std::lock_guard write_lock(write_mtx_);

  auto new_schema = std::make_shared<CollectionSchema>(*schema_);
  s = new_schema->drop_field(column_name);
  CHECK_RETURN_STATUS(s);

  if (writing_segment_->has_record()) {
    s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }

  auto staged = stage_column_segments(*new_schema);
  if (!staged) return staged.error();
  s = (*staged)->drop_column(column_name);
  CHECK_RETURN_STATUS(s);
  return commit_column_segments(new_schema, std::move(*staged));
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status CollectionImpl::alter_column(const std::string &column_name,
                                    const std::string &rename,
                                    const FieldSchema::Ptr &new_column_schema,
                                    const AlterColumnOptions &options) try {
  CHECK_COLLECTION_READONLY_RETURN_STATUS;

  std::lock_guard maintenance_lock(maintenance_mtx_);

  std::unique_lock lock(schema_handle_mtx_);
  CHECK_RETURN_STATUS(check_no_active_iterators("alter_column"));

  CHECK_DESTROY_RETURN_STATUS(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS(closed_, false);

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

  if (writing_segment_->has_record()) {
    s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }

  auto staged = stage_column_segments(*new_schema);
  if (!staged) return staged.error();
  s = (*staged)->alter_column(column_name, field_copy, options.concurrency_);
  CHECK_RETURN_STATUS(s);
  return commit_column_segments(new_schema, std::move(*staged));
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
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

Status CollectionImpl::handle_upsert(Doc &doc) {
  return writing_segment_->upsert(doc);
}

Status CollectionImpl::handle_update(Doc &doc) {
  uint64_t doc_id;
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

  auto old_doc = segment->fetch(doc_id, std::nullopt, true);
  if (!old_doc) {
    LOG_WARN("doc_id: %zu fetch doc failed", (size_t)doc_id);
    return Status::InternalError("Fetch doc failed");
  }
  old_doc->merge(doc);
  return writing_segment_->update(*old_doc, doc_id);
}

Status CollectionImpl::handle_insert(Doc &doc) {
  return writing_segment_->insert(doc);
}

Result<WriteResults> CollectionImpl::write_impl(std::vector<Doc> &docs,
                                                WriteMode mode) try {
  CHECK_READONLY_RETURN_STATUS_EXPECTED();

  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  for (auto &&doc : docs) {
    auto s = doc.validate_and_sanitize(schema_, mode == WriteMode::UPDATE);
    CHECK_RETURN_STATUS_EXPECTED(s);
  }

  // TODO: The granularity of the write_lock is too coarse.
  std::lock_guard write_lock(write_mtx_);

  WriteResults results;
  // validate write batch size
  if (docs.size() > kMaxWriteBatchSize) {
    CHECK_RETURN_STATUS_EXPECTED(Status::InvalidArgument(
        "Too many docs: ", docs.size(), " exceeds max write batch size of ",
        kMaxWriteBatchSize));
  }

  // Reserve before the first WAL append or segment switch. Reporting an
  // automatic flush failure must not require growing the result vector.
  results.reserve(docs.size());
  for (auto &&doc : docs) {
    if (need_switch_to_new_segment()) {
      auto s = switch_to_new_segment_for_writing();
      CHECK_RETURN_STATUS_EXPECTED(s);
    }

    Status s;

    switch (mode) {
      case WriteMode::UPSERT:
        s = handle_upsert(doc);
        break;
      case WriteMode::UPDATE:
        s = handle_update(doc);
        break;
      case WriteMode::INSERT:
        s = handle_insert(doc);
        break;
      default:
        s = Status::InvalidArgument("Invalid write mode");
    }

    results.push_back(std::move(s));
  }

  return results;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

bool CollectionImpl::need_switch_to_new_segment() const {
  return !writing_segment_->writable() ||
         writing_segment_->doc_count() >= schema_->max_doc_count_per_segment();
}

Result<SegmentManager::Ptr> CollectionImpl::stage_column_segments(
    const CollectionSchema &target) const try {
  auto staged = std::make_shared<SegmentManager>();
  for (const auto &segment : get_all_persist_segments()) {
    auto replacement = Segment::StageColumnChange(segment, target);
    if (!replacement) return tl::make_unexpected(replacement.error());
    const auto added = staged->add_segment(std::move(*replacement));
    CHECK_RETURN_STATUS_EXPECTED(added);
  }
  return staged;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

Status CollectionImpl::commit_column_segments(
    const CollectionSchema::Ptr &schema, SegmentManager::Ptr staged) try {
  auto next_version = version_manager_->get_current_version();
  next_version.set_schema(*schema);
  auto replacements = staged->get_segments();
  for (const auto &segment : replacements) {
    const auto updated =
        next_version.update_persisted_segment_meta(segment->meta());
    CHECK_RETURN_STATUS(updated);
    const auto prepared = Segment::PrepareColumnCommit(segment);
    CHECK_RETURN_STATUS(prepared);
  }
  const auto old_writer = writing_segment_;
  uint64_t writing_min_doc_id, ignored;
  old_writer->doc_id_range(&writing_min_doc_id, &ignored);
  auto committed = commit_schema_change_with_new_writing_segment(
      schema, old_writer, &next_version, writing_min_doc_id);
  CHECK_RETURN_STATUS(committed);
  segment_manager_ = std::move(staged);
  for (const auto &segment : replacements) Segment::CommitColumnChange(segment);
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status CollectionImpl::commit_schema_change_with_new_writing_segment(
    const CollectionSchema::Ptr &new_schema,
    const Segment::Ptr &old_writing_segment, Version *new_version,
    uint64_t writing_min_doc_id) try {
  if (new_version == nullptr) {
    return Status::InvalidArgument("new_version is null");
  }

  auto seg_options =
      SegmentOptions{false, options_.enable_mmap_, options_.max_buffer_size_,
                     options_.wal_sync_interval_ms_};
  auto new_writing_segment = Segment::CreateAndOpen(
      path_, *new_schema, allocate_segment_id(), writing_min_doc_id, id_map_,
      delete_store_, version_manager_, seg_options,
      Segment::WriterMode::Collection);
  if (!new_writing_segment) {
    return new_writing_segment.error();
  }
  PendingWriter pending(*new_writing_segment);
  new_version->reset_writing_segment_meta(new_writing_segment.value()->meta());
  new_version->set_next_segment_id(segment_id_allocator_.load());

  auto s = version_manager_->publish(std::move(*new_version));
  CHECK_RETURN_STATUS(s);
  pending.published();

  schema_ = new_schema;
  writing_segment_ = new_writing_segment.value();
  try {
    s = old_writing_segment->destroy();
    if (!s.ok()) {
      LOG_WARN("Failed to retire old writing segment: %s", s.message().c_str());
    }
  } catch (...) {
    // An already-published schema change must survive cleanup failure.
  }

  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status CollectionImpl::switch_to_new_segment_for_writing(
    const CollectionSchema::Ptr &schema) try {
  if (writing_segment_->doc_count() == 0 && writing_segment_->writable()) {
    return writing_segment_->flush();
  }

  // Create the replacement segment before sealing writing_segment_ so a
  // creation failure never leaves writing_segment_ sealed.
  uint64_t min_id, max_id;
  writing_segment_->doc_id_range(&min_id, &max_id);
  auto new_segment = Segment::CreateAndOpen(
      path_, schema == nullptr ? *schema_ : *schema, allocate_segment_id(),
      max_id + 1, id_map_, delete_store_, version_manager_,
      SegmentOptions{false, options_.enable_mmap_, options_.max_buffer_size_,
                     options_.wal_sync_interval_ms_},
      Segment::WriterMode::Collection);
  if (!new_segment) {
    return new_segment.error();
  }
  PendingWriter pending(*new_segment);

  if (!writing_segment_->sealed()) {
    auto s = writing_segment_->dump();
    CHECK_RETURN_STATUS(s);
  }

  Version version = version_manager_->get_current_version();
  auto persisted_meta = writing_segment_->meta();
  persisted_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(persisted_meta);
  CHECK_RETURN_STATUS(s);

  version.reset_writing_segment_meta(new_segment.value()->meta());
  version.set_next_segment_id(segment_id_allocator_.load());

  auto sealed = Segment::PrepareSealed(writing_segment_, *persisted_meta);
  auto prepared = segment_manager_->prepare_add(sealed);
  if (!prepared) return prepared.error();
  s = version_manager_->publish(std::move(version));
  CHECK_RETURN_STATUS(s);
  pending.published();

  segment_manager_->commit_add(std::move(*prepared));
  writing_segment_.swap(*new_segment);

  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Result<WriteResults> CollectionImpl::delete_(
    const std::vector<std::string> &pks) try {
  CHECK_READONLY_RETURN_STATUS_EXPECTED();

  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  // TODO: The granularity of the write_lock is too coarse.
  std::lock_guard write_lock(write_mtx_);
  WriteResults results;
  if (pks.size() > results.max_size()) {
    return tl::make_unexpected(ResourceExhausted());
  }
  results.reserve(pks.size());
  if (!pks.empty() && !writing_segment_->writable()) {
    auto s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS_EXPECTED(s);
  }
  for (auto &&pk : pks) {
    Status s = writing_segment_->Delete(pk);
    results.push_back(std::move(s));
  }

  return results;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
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

  // The matched set decides what gets deleted, so it must reflect one
  // collection state: hold write_mtx_ shared across the scan to exclude
  // concurrent write batches. Plain queries tolerate a mid-write view and skip
  // this; delete needs the stronger guarantee.
  auto ret = [&]() {
    std::shared_lock<std::shared_mutex> write_lock(write_mtx_);
    return sql_engine_->execute(schema_, std::move(query),
                                get_all_segments_unsafe());
  }();
  if (!ret.has_value()) {
    return ret.error();
  }

  // TODO: The granularity of the write_lock is too coarse.
  std::lock_guard write_lock(write_mtx_);
  if (!ret.value().empty() && !writing_segment_->writable()) {
    auto s = switch_to_new_segment_for_writing();
    CHECK_RETURN_STATUS(s);
  }
  for (auto &doc : ret.value()) {
    Status s = writing_segment_->Delete(doc->doc_id());
    if (!s.ok()) {
      LOG_ERROR("Delete doc_id: %zu failed", (size_t)doc->doc_id());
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
CollectionImpl::resolve_internal_ids(const std::vector<int64_t> &ids) const {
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
    const auto doc = segment->fetch(doc_id, no_fields, false);
    if (!doc) {
      resolved.emplace_back(std::nullopt);
      continue;
    }
    resolved.emplace_back(doc->pk());
  }
  return resolved;
}

Result<DocPtrList> CollectionImpl::query(const MultiQuery &query) const {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  return query_unsafe(query);
}

template <typename Query>
Result<internal::QueryResultSnapshot>
CollectionImpl::query_result_snapshot_impl(const Query &query) const {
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
      auto result = query_internal_ids_unsafe(query, true, true);
      if (!result) return tl::make_unexpected(result.error());
      CombinedVectorColumnIndexer::sort_query_results(
          it->second.metric_type, result->ids.data(), result->scores.data(),
          result->ids.size());
      std::vector<int> rows;
      rows.reserve(result->ids.size());
      for (const auto id : result->ids) {
        if (id == -1) break;
        if (id < 0 || id > std::numeric_limits<int>::max()) {
          return tl::make_unexpected(
              Status::InternalError("Invalid dense query row ID"));
        }
        rows.push_back(static_cast<int>(id));
      }
      DocPtrList docs;
      if (rows.empty()) return docs;
      auto table = read_only_segments_[0]->fetch({USER_ID}, rows);
      if (!table || table->num_rows() != static_cast<int64_t>(rows.size())) {
        return tl::make_unexpected(
            Status::InternalError("Failed to fetch dense query primary keys"));
      }
      docs.reserve(rows.size());
      size_t offset = 0;
      for (const auto &chunk : table->column(0)->chunks()) {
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

  auto segments = get_all_segments();
  // FTS expressions still require validation when the collection is empty.
  if (segments.empty() && !query.target_.get_fts_clause()) {
    return DocPtrList();
  }

  if (!need_sanitize) {
    return sql_engine_->execute(schema_, query, segments);
  }

  // Sparse needs sanitization: make a mutable copy and sort indices in place.
  SearchQuery sanitized_query = query;
  auto ss = sanitize_sparse_vector(sanitized_query.target_, field_schema);
  CHECK_RETURN_STATUS_EXPECTED(ss);
  return sql_engine_->execute(schema_, std::move(sanitized_query), segments);
}

Result<DocPtrList> CollectionImpl::query_unsafe(const MultiQuery &query) const {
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
  std::vector<FieldSchema::Ptr> field_schemas;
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

  auto segments = get_all_segments();

  auto execute_query = [&](SearchQuery &pending) -> Result<DocPtrList> {
    auto engine = sqlengine::SQLEngine::create(std::make_shared<Profiler>());
    return engine->execute(schema_, std::move(pending), segments);
  };

  std::vector<Result<DocPtrList>> results(pending_queries.size());

  // Single-segment queries have no segment-level fanout; multi-segment queries
  // already use the query pool per sub-query.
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

  std::vector<DocPtrList> query_results;
  query_results.reserve(pending_queries.size());
  for (size_t i = 0; i < pending_queries.size(); ++i) {
    if (!results[i]) {
      return tl::make_unexpected(results[i].error());
    }
    query_results.push_back(std::move(results[i].value()));
  }

  // Execute each sub-query's validation before the empty-result fast path.
  if (segments.empty()) {
    return DocPtrList();
  }

  // Dispatch rerank — schema info injected via field_schemas
  return reranker::rerank(query.rerank, query_results, field_schemas,
                          query.topk);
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

  auto segments = get_all_segments();
  // Keep FTS capability checks consistent with ordinary and multi queries.
  if (segments.empty() && !query.target_.get_fts_clause()) {
    return GroupResults();
  }

  if (!need_sanitize) {
    return sql_engine_->execute_group_by(schema_, query, segments);
  }

  // Sparse needs sanitization: make a mutable copy and sort indices in place.
  GroupByVectorQuery sanitized_query = query;
  auto ss = sanitize_sparse_vector(sanitized_query.target_, field_schema);
  CHECK_RETURN_STATUS_EXPECTED(ss);
  return sql_engine_->execute_group_by(schema_, sanitized_query, segments);
}

Result<DocPtrMap> CollectionImpl::fetch(
    const std::vector<std::string> &pks,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) const {
  std::shared_lock lock(schema_handle_mtx_);

  CHECK_DESTROY_RETURN_STATUS_EXPECTED(destroyed_, false);
  CHECK_CLOSED_RETURN_STATUS_EXPECTED(closed_, false);

  auto segments = get_all_segments();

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
      if (!inserted) continue;
      entries.push_back(&*output);
    }
    // The usual all-distinct batch can use the caller's keys directly. Only
    // duplicate inputs need a compact key vector, in first-occurrence order.
    std::vector<std::string> unique_keys;
    const auto *lookup_keys = &pks;
    if (entries.size() != pks.size()) {
      unique_keys.reserve(entries.size());
      for (const auto *entry : entries) unique_keys.push_back(entry->first);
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
      if (new_batch) batches.push_back(Batch{segment, {}, {}});
      auto &batch = batches[index->second];
      batch.ids.push_back(doc_id);
      // unordered_map rehash preserves references to its mapped values.
      batch.output.push_back(&entries[i]->second);
    }
    for (auto &batch : batches) {
      auto docs = batch.segment->fetch_batch(batch.ids, output_fields, false);
      for (size_t row = 0; row < batch.ids.size(); ++row) {
        *batch.output[row] = std::move(docs[row]);
      }
    }
    return results;
  }

  for (auto &pk : pks) {
    uint64_t doc_id;
    auto status = id_map_->get(pk, &doc_id);
    CHECK_RETURN_STATUS_EXPECTED(status);
    if (doc_id == INVALID_DOC_ID || delete_store_->is_deleted(doc_id)) {
      results.insert({pk, nullptr});
      continue;
    }
    auto segment = find_segment_by_doc_id(doc_id, segments);
    if (!segment) {
      LOG_WARN("doc_id: %zu segment not found", (size_t)doc_id);
      results.insert({pk, nullptr});
      continue;
    }
    results.insert({pk, segment->fetch(doc_id, output_fields, include_vector)});
  }

  return results;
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

Status CollectionImpl::recovery() {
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
  schema_ = std::make_shared<CollectionSchema>(v.schema());
  options_.enable_mmap_ = v.enable_mmap();
  s = recover_idmap_and_delete_store(v);
  CHECK_RETURN_STATUS(s);

  // recover persist segments
  segment_manager_ = std::make_shared<SegmentManager>();

  auto segment_metas = v.persisted_segment_metas();

  // Remove crash-leftover segment dirs and DDL-staged column artifacts before
  // opening segments; safe under the exclusive file lock held above. Read-only
  // opens hold only a shared lock and must not modify the collection.
  if (!options_.read_only_) {
    cleanup_orphan_segment_dirs(v, segment_metas);
    cleanup_orphan_column_artifacts(v, segment_metas);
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

  // recover writing segment
  auto writing_segment =
      Segment::Open(path_, *schema_, *v.writing_segment_meta(), id_map_,
                    delete_store_, version_manager_, seg_options);
  if (!writing_segment) {
    return writing_segment.error();
  }

  writing_segment_ = writing_segment.value();
  segment_id_allocator_.store(v.next_segment_id());

  // recover id map & delete store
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

// Removes segment directories that `version` does not reference: numeric
// directories absent from the persisted set and the writing segment, plus
// `<id>.tmp` compact outputs that were never renamed. Best-effort: a
// directory that cannot be removed is only logged, since it is no worse
// than the leftover itself. Must be called with the exclusive collection
// file lock held.
void CollectionImpl::cleanup_orphan_segment_dirs(
    const Version &version, const SegmentMetas &metas) try {
  // Complete the reference set and directory scan before any deletion.
  std::unordered_set<SegmentID> referenced_ids;
  referenced_ids.reserve(metas.size());
  for (const auto &meta : metas) {
    referenced_ids.insert(meta->id());
  }
  if (version.writing_segment_meta()) {
    referenced_ids.insert(version.writing_segment_meta()->id());
  }

  // A name counts as a segment id only if it round-trips through the id
  // formatting (all digits, no leading zeros, fits SegmentID); anything
  // else was not created by the collection and is left untouched.
  auto parse_segment_id = [](const std::string &name, SegmentID *id) {
    if (name.empty() || name.size() > 10) {
      return false;
    }
    uint64_t value = 0;
    for (char c : name) {
      if (c < '0' || c > '9') {
        return false;
      }
      value = value * 10 + (c - '0');
    }
    if (value > std::numeric_limits<SegmentID>::max() ||
        std::to_string(value) != name) {
      return false;
    }
    *id = static_cast<SegmentID>(value);
    return true;
  };

  // Collect candidates first and remove them after the scan: deleting an
  // entry while iterating a directory is implementation-defined, and this
  // matches the CleanupDirectory precedent.
  std::vector<std::string> orphan_names;
  std::vector<std::string> orphan_delete_files;
  const std::string delete_prefix =
      std::string(GetFileName(FileID::DELETE_FILE)) + ".";
  const uint32_t active_delete_suffix = version.delete_snapshot_path_suffix();
  std::error_code ec;
  std::filesystem::directory_iterator it(
      ailego::FileHelper::PathFromUtf8(path_), ec);
  std::filesystem::directory_iterator end;
  while (!ec && it != end) {
    std::error_code entry_ec;
    if (it->is_directory(entry_ec) && !entry_ec) {
      const std::string name =
          ailego::FileHelper::PathToUtf8(it->path().filename());

      std::string stem = name;
      bool is_tmp = false;
      if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
        stem = name.substr(0, name.size() - 4);
        is_tmp = true;
      }

      SegmentID segment_id = 0;
      if (parse_segment_id(stem, &segment_id) &&
          (is_tmp || referenced_ids.count(segment_id) == 0)) {
        orphan_names.push_back(name);
      }
    } else if (it->is_regular_file(entry_ec) && !entry_ec) {
      const std::string name =
          ailego::FileHelper::PathToUtf8(it->path().filename());
      if (name.size() > delete_prefix.size() &&
          name.compare(0, delete_prefix.size(), delete_prefix) == 0) {
        SegmentID suffix = 0;
        if (parse_segment_id(name.substr(delete_prefix.size()), &suffix) &&
            suffix != active_delete_suffix) {
          orphan_delete_files.push_back(name);
        }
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
    if (FileHelper::RemoveDirectory(orphan_path)) {
      LOG_WARN(
          "Recovery removed orphan segment directory not referenced by "
          "manifest: path=%s",
          orphan_path.c_str());
    } else {
      const auto error = ailego::FileHelper::GetLastErrorString();
      LOG_WARN(
          "Recovery failed to remove orphan segment directory not referenced "
          "by manifest: path=%s, error=%s",
          orphan_path.c_str(), error.c_str());
    }
  }
  for (const auto &name : orphan_delete_files) {
    auto orphan_path = ailego::FileHelper::PathJoin(path_, name);
    if (FileHelper::RemoveFile(orphan_path)) {
      LOG_WARN(
          "Recovery removed orphan delete snapshot not referenced by "
          "manifest: path=%s",
          orphan_path.c_str());
    } else {
      const auto error = ailego::FileHelper::GetLastErrorString();
      LOG_WARN(
          "Recovery failed to remove orphan delete snapshot not referenced "
          "by manifest: path=%s, error=%s",
          orphan_path.c_str(), error.c_str());
    }
  }
} catch (const std::bad_alloc &) {
  LOG_WARN("Insufficient memory for orphan directory cleanup");
}

// Reclaims DDL-staged column artifacts left behind by an interrupted schema
// change. Only files carrying a `.ddl.tmp` ownership marker are inspected:
// artifacts referenced by the active manifest keep their data and drop the
// stale marker; unreferenced artifacts are removed along with their marker.
// Must be called with the exclusive collection file lock held before opening
// segments.
void CollectionImpl::cleanup_orphan_column_artifacts(
    const Version &version, const SegmentMetas &metas) try {
  auto parse_block_id = [](const std::string &text, BlockID *id) {
    if (text.empty() || text.size() > 10) return false;
    uint64_t value = 0;
    for (char c : text) {
      if (c < '0' || c > '9') return false;
      value = value * 10 + (c - '0');
    }
    if (value > std::numeric_limits<BlockID>::max() ||
        std::to_string(value) != text) {
      return false;
    }
    *id = static_cast<BlockID>(value);
    return true;
  };

  struct StagedArtifact {
    std::string artifact_name;
    BlockType type;
    BlockID block_id;
    bool is_dir;
    bool is_parquet;
    bool referenced{false};
  };

  const std::string marker_suffix(FileHelper::kColumnStageMarkerSuffix);
  auto parse_artifact = [&](const std::string &marker_name,
                            StagedArtifact *out) -> bool {
    if (marker_name.size() <= marker_suffix.size() ||
        marker_name.compare(marker_name.size() - marker_suffix.size(),
                            marker_suffix.size(), marker_suffix) != 0) {
      return false;
    }
    const std::string artifact =
        marker_name.substr(0, marker_name.size() - marker_suffix.size());
    constexpr char kIndexPrefix[] = "scalar.index.";
    constexpr char kFtsPrefix[] = "fts.";
    constexpr char kIndexSuffix[] = ".rocksdb";
    constexpr char kScalarPrefix[] = "scalar.";
    constexpr char kParquetSuffix[] = ".parquet";
    constexpr char kIpcSuffix[] = ".ipc";
    auto match = [&](const char *prefix, size_t prefix_len, const char *suffix,
                     size_t suffix_len, BlockType type, bool is_dir,
                     bool is_parquet) -> bool {
      if (artifact.size() <= prefix_len + suffix_len ||
          artifact.compare(0, prefix_len, prefix) != 0 ||
          artifact.compare(artifact.size() - suffix_len, suffix_len, suffix) !=
              0) {
        return false;
      }
      BlockID block_id = 0;
      if (!parse_block_id(
              artifact.substr(prefix_len,
                              artifact.size() - prefix_len - suffix_len),
              &block_id)) {
        return false;
      }
      *out = {artifact, type, block_id, is_dir, is_parquet};
      return true;
    };
    return match(kIndexPrefix, sizeof(kIndexPrefix) - 1, kIndexSuffix,
                 sizeof(kIndexSuffix) - 1, BlockType::SCALAR_INDEX, true,
                 false) ||
           match(kFtsPrefix, sizeof(kFtsPrefix) - 1, kIndexSuffix,
                 sizeof(kIndexSuffix) - 1, BlockType::FTS_INDEX, true, false) ||
           match(kScalarPrefix, sizeof(kScalarPrefix) - 1, kParquetSuffix,
                 sizeof(kParquetSuffix) - 1, BlockType::SCALAR, false, true) ||
           match(kScalarPrefix, sizeof(kScalarPrefix) - 1, kIpcSuffix,
                 sizeof(kIpcSuffix) - 1, BlockType::SCALAR, false, false);
  };

  auto cleanup_segment = [&](const SegmentMeta::Ptr &meta) {
    const std::string seg_dir = FileHelper::MakeSegmentPath(path_, meta->id());
    std::vector<StagedArtifact> staged;
    std::error_code ec;
    std::filesystem::directory_iterator it(
        ailego::FileHelper::PathFromUtf8(seg_dir), ec);
    std::filesystem::directory_iterator end;
    while (!ec && it != end) {
      std::error_code entry_ec;
      if (it->is_regular_file(entry_ec) && !entry_ec) {
        StagedArtifact item;
        if (parse_artifact(
                ailego::FileHelper::PathToUtf8(it->path().filename()), &item)) {
          staged.push_back(std::move(item));
        }
      }
      it.increment(ec);
    }
    if (ec) {
      LOG_WARN(
          "Failed to list segment directory for DDL artifact cleanup: "
          "path=%s, error=%s",
          seg_dir.c_str(), ec.message().c_str());
      return;
    }

    if (!segment_detail::MarkReferencedColumnArtifacts(
            meta->persisted_blocks(), version.enable_mmap(), staged)) {
      LOG_WARN("Insufficient memory for DDL cleanup in segment %u", meta->id());
      return;
    }
    for (const auto &item : staged) {
      try {
        const auto path =
            ailego::FileHelper::PathJoin(seg_dir, item.artifact_name);
        if (!segment_detail::CleanupColumnArtifact(path, item.is_dir,
                                                   item.referenced)) {
          LOG_WARN("Deferred DDL cleanup for %s", path.c_str());
        }
      } catch (const std::bad_alloc &) {
        LOG_WARN("Deferred DDL cleanup of block %u", item.block_id);
      }
    }
  };
  for (const auto &meta : metas) {
    try {
      cleanup_segment(meta);
    } catch (const std::bad_alloc &) {
      LOG_WARN("Deferred DDL cleanup of segment %u", meta->id());
    }
  }
} catch (const std::bad_alloc &) {
  LOG_WARN("Insufficient memory for DDL artifact cleanup");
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

  // init version manager
  s = init_version_manager();
  CHECK_RETURN_STATUS(s);

  // create segment
  s = init_writing_segment();
  CHECK_RETURN_STATUS(s);
  PendingWriter pending(writing_segment_);
  segment_manager_ = std::make_shared<SegmentManager>();

  // init version
  Version version;
  version.set_schema(*schema_);
  version.set_enable_mmap(options_.enable_mmap_);
  version.reset_writing_segment_meta(writing_segment_->meta());
  version.set_id_map_path_suffix(0);
  version.set_delete_snapshot_path_suffix(0);
  version.set_next_segment_id(1);

  s = version_manager_->apply(version);
  CHECK_RETURN_STATUS(s);
  s = version_manager_->flush();
  CHECK_RETURN_STATUS(s);
  pending.published();

  segment_id_allocator_.store(1);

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
  // when first create collection, delete store will flush a empty snapshot
  delete_store_->flush(delete_store_path);

  return Status::OK();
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
      path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_, options,
      Segment::WriterMode::Collection);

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
  std::shared_lock<std::shared_mutex> write_lock(write_mtx_);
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

  // Validate before sealing the writing segment so invalid options fail fast
  // without leaving a sealed-segment side effect.
  auto columns = build_iterator_columns(options);
  if (!columns) {
    return tl::make_unexpected(columns.error());
  }
  impl->iterator_columns = std::move(columns.value());

  {
    std::lock_guard<std::shared_mutex> write_lock(write_mtx_);

    if (options_.read_only_) {
      // No flushing on read-only collections; include the writing segment
      // (SegmentImpl::scan reads its in-memory block), which is stable since
      // no concurrent writes exist.
      impl->segments = get_all_segments_unsafe();
    } else {
      // Seal the writing segment so concurrent writes cannot mutate the
      // snapshot; has_record() also covers delete-only segments.
      if (writing_segment_->has_record()) {
        auto s = switch_to_new_segment_for_writing();
        CHECK_RETURN_STATUS_EXPECTED(s);
      }
      impl->segments = get_all_persist_segments();
    }

    impl->delete_store = delete_store_->clone();
  }

  impl->filter = impl->delete_store->make_filter();
  return impl;
}

Result<DocIterator::Ptr> CollectionImpl::create_iterator(
    const IteratorOptions &options) try {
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
  // Don't arm the callback while construction can still fail. Destroying
  // an armed Impl here would reacquire schema_handle_mtx_ on this thread.
  std::function<void()> release_slot = [this] { decrement_active_iterators(); };
  auto *raw_impl = impl.get();
  auto iterator = std::make_shared<DocIterator>(std::move(impl));
  raw_impl->release_slot = std::move(release_slot);
  ++active_iterators_;
  return iterator;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

void CollectionImpl::decrement_active_iterators() {
  std::unique_lock lock(schema_handle_mtx_);
  --active_iterators_;
  if (active_iterators_ == 0) {
    iterator_cv_.notify_all();
  }
}

}  // namespace zvec
