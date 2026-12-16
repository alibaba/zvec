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

#include "segment.h"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <ailego/parallel/multi_thread_list.h>
#include <ailego/pattern/defer.h>
#include <ailego/pattern/scope_guard.h>
#include <arrow/ipc/reader.h>
#include <arrow/table.h>
#include <arrow/util/iterator.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/parallel/thread_queue.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/db/config.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include <zvec/db/type.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/common/status_helper.h"
#include "db/common/typedef.h"
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_indexer.h"
#include "db/index/column/fts_column/fts_pipeline.h"
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/column/vector_column/vector_column_indexer.h"
#include "db/index/column/vector_column/vector_column_params.h"
#include "db/index/common/doc_field_converter.h"
#include "db/index/common/index_filter.h"
#include "db/index/common/meta.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/storage/base_forward_store.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/memory_forward_store.h"
#include "db/index/storage/mmap_forward_store.h"
#include "db/index/storage/store_helper.h"
#include "db/index/storage/wal/wal_file.h"
#include "zvec/core/framework/index_provider.h"
#include "column_merging_reader.h"
#include "sql_expr_parser.h"

namespace zvec {

void global_init() {
  static std::once_flag once;
  // run once
  std::call_once(once, []() {
    auto status = arrow::compute::Initialize();
    if (!status.ok()) {
      LOG_ERROR("arrow compute init failed: [%s]", status.ToString().c_str());
      abort();
    }
  });
}

class SegmentImpl : public Segment,
                    public std::enable_shared_from_this<SegmentImpl> {
 public:
  using Ptr = std::shared_ptr<SegmentImpl>;

  class SegmentIndexFilter : public IndexFilter {
   public:
    SegmentIndexFilter(const DeleteStore::Ptr &delete_store,
                       SegmentImpl::Ptr impl)
        : delete_store_(delete_store), impl_(impl) {}

    bool is_filtered(uint64_t id) const override;

   private:
    DeleteStore::Ptr delete_store_;
    std::weak_ptr<SegmentImpl> impl_;
  };

  SegmentImpl(const std::string &path, const CollectionSchema &schema,
              const SegmentMeta &segment_meta, const IDMap::Ptr &id_map,
              const DeleteStore::Ptr &delete_store,
              const VersionManager::Ptr &version_manager,
              std::shared_ptr<std::vector<uint64_t>> doc_ids = {})
      : segment_id_(segment_meta.id()),
        path_(path),
        collection_schema_(std::make_shared<CollectionSchema>(schema)),
        segment_meta_(std::make_shared<SegmentMeta>(segment_meta)),
        version_manager_(version_manager),
        id_map_(id_map),
        delete_store_(delete_store),
        doc_ids_(doc_ids ? std::move(doc_ids)
                         : std::make_shared<std::vector<uint64_t>>()) {
    seg_path_ = FileHelper::MakeSegmentPath(path_, segment_meta.id());
    segment_detail::InitPersistBlockContainers(persist_block_metas_);
    segment_detail::InitPersistBlockContainers(persist_block_offsets_);
  }

  virtual ~SegmentImpl() {
    try {
      auto s = close();
      if (!s.ok()) {
        LOG_ERROR("Failed to close segment[%d] during destruction: %s", id(),
                  s.message().c_str());
      }
    } catch (...) {
      // Initialization and publication can also fail while unwinding.
    }
    if (column_change_) {
      for (const auto &[type, block] : column_change_->created) {
        remove_column_artifact(type, block);
      }
      for (const auto &[type, block] : column_change_->retired) {
        remove_column_stage_marker(type, block);
      }
    }
    if (need_destroyed_) {
      try {
        if (!FileHelper::RemoveDirectory(seg_path_)) {
          LOG_WARN("Cleanup of retired segment[%d] deferred until reopen",
                   id());
        }
      } catch (...) {
        // A writable reopen also collects unreferenced segment directories.
      }
    }
  }

  Ptr prepare_sealed(const SegmentMeta &meta) const;
  Ptr prepare_vector_reload(
      const VectorIndexTask &task, const CollectionSchema &schema,
      std::vector<VectorColumnIndexer::Ptr> &retired) const;
  Result<Segment::Ptr> stage_column_change(
      const CollectionSchema &target) const;
  Status prepare_column_commit();
  void commit_column_change() noexcept;

  SegmentID id() const override;

  void doc_id_range(uint64_t *min_id, uint64_t *max_id) const override;

  uint64_t doc_count_snapshot() const override;

  SegmentMeta::Ptr meta() const override;
  bool vector_indexed(const std::string &column) const override;

  uint64_t doc_count(const IndexFilter::Ptr filter = nullptr) override;

  bool has_record() override;

  Status insert(Doc &doc) override;

  Status update(Doc &doc, uint64_t previous_id) override;

  Status upsert(Doc &doc) override;

  Status Delete(const std::string &pk) override;

  Status Delete(uint64_t g_doc_id) override;

  Doc::Ptr fetch(uint64_t g_doc_id,
                 const std::optional<std::vector<std::string>> &output_fields =
                     std::nullopt,
                 bool include_vector = true) override;

  DocPtrList fetch_batch(
      const std::vector<uint64_t> &doc_ids,
      const std::optional<std::vector<std::string>> &output_fields,
      bool include_vector) override;

  CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
      const std::string &field_name) const override;

  CombinedVectorColumnIndexer::Ptr get_quant_combined_vector_indexer(
      const std::string &field_name) const override;

  VectorColumnIndexer::Ptr get_memory_vector_indexer(
      const std::string &field_name);

  VectorColumnIndexer::Ptr get_memory_quant_vector_indexer(
      const std::string &field_name);

  std::vector<VectorColumnIndexer::Ptr> get_vector_indexer(
      const std::string &field_name) const override;

  std::vector<VectorColumnIndexer::Ptr> get_quant_vector_indexer(
      const std::string &field_name) const override;

  InvertedColumnIndexer::Ptr get_scalar_indexer(
      const std::string &field_name) const override;

  fts::FtsColumnIndexerPtr get_fts_indexer(
      const std::string &field_name) const override;

  Result<std::vector<fts::FtsResult>> fts_search(
      const std::string &field_name, const fts::FtsAstNode &ast,
      const fts::FtsQueryParams &params) override;

  const IndexFilter::Ptr get_filter() override;

  Status create_all_vector_indexes(
      int concurrency, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *quant_vector_indexers) override;

  Status create_vector_index(
      const std::string &column, const IndexParams::Ptr &index_params,
      int concurrency, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *quant_vector_indexers) override;

  Status drop_vector_index(
      const std::string &column, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers) override;

  Status reload_vector_index(
      const CollectionSchema &schema, const SegmentMeta::Ptr &new_segment_meta,
      const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          &vector_indexers,
      const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          &quant_vector_indexers) override;

  bool vector_index_ready(const std::string &column,
                          const IndexParams::Ptr &index_params) const override;

  bool all_vector_index_ready() const override;

  Status create_scalar_index(const std::vector<std::string> &columns,
                             const IndexParams::Ptr &index_params,
                             SegmentMeta::Ptr *new_segment_meta,
                             InvertedIndexer::Ptr *new_scalar_indexer,
                             segment_detail::IndexStage &stage) override;

  Status drop_scalar_index(const std::vector<std::string> &columns,
                           SegmentMeta::Ptr *new_segment_meta,
                           InvertedIndexer::Ptr *new_scalar_indexer,
                           segment_detail::IndexStage &stage) override;

  Status reload_scalar_index(
      const CollectionSchema &schema, const SegmentMeta::Ptr &segment_meta,
      const InvertedIndexer::Ptr &scalar_indexer) override;

  Status create_fts_index(const std::string &column,
                          const IndexParams::Ptr &index_params,
                          SegmentMeta::Ptr *new_segment_meta,
                          FtsIndexer::Ptr *output_fts_indexer,
                          segment_detail::IndexStage &stage) override;

  Status drop_fts_index(const std::string &column,
                        SegmentMeta::Ptr *new_segment_meta,
                        FtsIndexer::Ptr *output_fts_indexer,
                        segment_detail::IndexStage &stage) override;

  Status reload_fts_index(const CollectionSchema &schema,
                          const SegmentMeta::Ptr &segment_meta,
                          const FtsIndexer::Ptr &new_fts_indexer) override;

  Status dump() override;

  bool sealed() const override {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    return sealed_;
  }

  bool writable() const override {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    return !sealed_ && !sealing_started_;
  }

  void remove_writing_forward_block() override;

  Status flush() override;
  Status sync_wal() override;
  Status flush_for_close();
  void suppress_close_flush() noexcept {
    close_flush_attempted_ = true;
  }

  Status destroy() override;

  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &segment_doc_ids) const override;

  ExecBatchPtr fetch(const std::vector<std::string> &columns,
                     int segment_doc_id) const override;

  arrow::Result<ForwardReadState> prepare_forward_read(
      const std::vector<std::string> &columns, bool with_deletion) override;

  bool has_identity_doc_ids() const override {
    return has_identity_doc_ids_;
  }

  // Gather stable insertion ordinals without Arrow/user-ID materialization.
  Status get_global_doc_ids(std::vector<int64_t> &doc_ids) const override;

  RecordBatchReaderPtr scan(
      const std::vector<std::string> &columns) const override;

  Status add_column(FieldSchema::Ptr column_schema,
                    const std::string &expression,
                    const AddColumnOptions &options) override;

  Status alter_column(const std::string &column_name,
                      const FieldSchema::Ptr &new_column_schema,
                      const AlterColumnOptions &options) override;

  Status drop_column(const std::string &column_name) override;

 public:
  Status Open(const SegmentOptions &options);
  Status create(const SegmentOptions &options, uint64_t min_doc_id,
                WriterMode mode);

 private:
  Status close();
  Ptr clone_sealed(const CollectionSchema &schema,
                   const SegmentMeta &meta) const;
  // Caller holds seg_mtx_ exclusively (insert, dump, close, or public flush).
  Status flush_unsafe(bool reopen_for_serving = true);
  bool ready_for_dump_block();

  // Helper functions for Open()
  Status load_persist_scalar_blocks();
  Status load_scalar_index_blocks(bool create = false);
  Status load_vector_index_blocks();
  Status init_memory_components();
  Status finish_memory_components(const WritingSegmentDelta &delta,
                                  bool reopen_for_serving,
                                  const std::function<Status()> &publish);

  template <typename T>
  using PersistedBlocks = segment_detail::PersistedBlocks<T>;
  void fresh_persist_block_offset();
  static void build_persist_block_offsets(const SegmentMeta &segment_meta,
                                          PersistedBlocks<int> &offsets,
                                          PersistedBlocks<BlockMeta> &metas);
  int find_persist_block_id(BlockType type, int segment_doc_id,
                            const std::string &col_name = "",
                            int *out_offset_idx = nullptr) const;
  const std::vector<int> &get_persist_block_offsets(
      BlockType type, const std::string &col_name = "") const;
  const std::vector<BlockMeta> &get_persist_block_metas(
      BlockType type, const std::string &col_name = "") const;

  VectorColumnIndexer::Ptr create_vector_indexer(const std::string &field_name,
                                                 const FieldSchema &field,
                                                 BlockID block_id,
                                                 bool is_quantized = false);

  Result<VectorColumnIndexer::Ptr> merge_vector_indexer(
      const std::string &index_file_path, const FieldSchema &field,
      const std::vector<VectorColumnIndexer::Ptr> &source_indexers,
      int concurrency);

  // Helper functions for Insert/Update/Upsert/Delete
  template <typename ValueType>
  Status insert_scalar(InvertedColumnIndexer::Ptr &indexer, const Doc &doc,
                       const FieldSchema::Ptr &field);
  template <typename ValueType>
  Status insert_vector(VectorColumnIndexer::Ptr &indexer, const Doc &doc,
                       const FieldSchema::Ptr &field);

  Status insert_scalar_indexer(Doc &doc);
  Status insert_fts_indexer(Doc &doc);
  Status insert_vector_indexer(Doc &doc);
  Status internal_insert(Doc &doc, uint64_t previous_id = INVALID_DOC_ID);
  Status internal_update(Doc &doc);
  Status internal_delete(const Doc &doc);

  Status open_indexes();
  Status recover();
  Result<Doc::Ptr> read_wal_document(WalFile &wal, uint64_t *next_doc_id) const;
  Status append_wal(const Doc &doc);
  Status remove_retired_wal();

  Result<uint64_t> get_global_doc_id(uint32_t segment_doc_id) const;

  Result<BlockID> allocate_block_id();
  Result<BlockID> allocate_unused_block_id(BlockType type);
  Result<BlockID> reserve_ddl_block(BlockType type, std::string &path);

  bool validate(const std::vector<std::string> &columns) const;

  Doc::Ptr fetch_direct_doc_unsafe(const std::vector<std::string> &columns,
                                   const std::shared_ptr<arrow::Schema> &schema,
                                   int row) const;

  std::vector<std::string> fetch_columns(
      const std::optional<std::vector<std::string>> &output_fields) const;

  struct FetchProjection {
    std::vector<std::string> columns;
    std::shared_ptr<arrow::Schema> schema;
  };
  bool build_fetch_projection(
      const std::optional<std::vector<std::string>> &output_fields,
      FetchProjection &projection) const;
  std::shared_ptr<const FetchProjection> default_fetch_projection() const;
  void invalidate_fetch_projection();

  Status reopen_invert_indexer(bool read_only = false);
  Status remove_invert_column(const std::string &column);
  Status sync_invert_columns();
  template <typename Mutation>
  Status apply_column_update(Mutation mutate);
  Status erase_column_blocks(const std::string &column_name);
  void prepare_column_reads();
  Result<BlockID> allocate_column_block(BlockType type);
  std::string column_artifact_path(BlockType type, BlockID block) const;
  void remove_column_stage_marker(BlockType type, BlockID block) const noexcept;
  void remove_column_artifact(BlockType type, BlockID block) const noexcept;


  // FTS helpers
  Status open_fts_indexers(bool create);
  Status close_fts_indexers();
  Status flush_fts_indexers();
  Status dump_fts_indexers();

  Status insert_array_to_invert_indexer(
      const FieldSchema::Ptr &schema,
      const std::shared_ptr<arrow::ChunkedArray> &data,
      InvertedColumnIndexer::Ptr *column_indexer);

  // Require seg_mtx_; the public fetch() overloads take it before entering, so
  // a nested fetch never locks it twice.
  TablePtr fetch_unsafe(const std::vector<std::string> &columns,
                        const std::vector<int> &segment_doc_ids) const;
  ExecBatchPtr fetch_exec_unsafe(const std::vector<std::string> &columns,
                                 int segment_doc_id) const;
  TablePtr fetch_normal(const std::vector<std::string> &columns,
                        const std::shared_ptr<arrow::Schema> &result_schema,
                        const std::vector<int> &segment_doc_ids) const;
  TablePtr fetch_shared_block(
      const std::vector<std::string> &columns,
      const std::shared_ptr<arrow::Schema> &result_schema,
      const std::vector<int> &segment_doc_ids) const;

  // For performance tuning
  TablePtr fetch_perf(const std::vector<std::string> &columns,
                      const std::shared_ptr<arrow::Schema> &result_schema,
                      const std::vector<int> &segment_doc_ids,
                      const std::vector<uint64_t> &chunk_offsets) const;

  const std::vector<uint64_t> *get_fetch_perf_chunk_offsets(
      const std::vector<std::string> &columns) const;

  // Arrow fields of locked fetch for `columns`. Caller holds seg_mtx_.
  arrow::Result<arrow::FieldVector> forward_fields_unsafe(
      const std::vector<std::string> &columns) const;

  struct PersistedReadState;
  using PersistedReadStatePtr = std::shared_ptr<const PersistedReadState>;

  // Builds the read state from the current schema, meta and stores. Returns
  // null when the segment does not use one (no mmap, or a writing segment
  // that is not read-only).
  Result<PersistedReadStatePtr> build_persisted_read_state() const;

  // Replaces the read state; never fails. A failed build leaves no state, so
  // forward reads use locked fetch. Called before Open publishes the segment
  // or under exclusive seg_mtx_.
  void publish_persisted_read_state();

 private:
  // scalar forward (uses segment-local doc ID)
  MemForwardStore::Ptr memory_store_;
  std::vector<BaseForwardStore::Ptr> persist_stores_;

  // scalar index (uses segment-local doc ID)
  InvertedIndexer::Ptr invert_indexers_;

  // FTS index (uses segment-local doc ID)
  FtsIndexer::Ptr fts_indexer_;
  bool has_fts_{false};

  // vector index (uses block-local doc ID, each indexer starts from 0)
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      memory_vector_indexers_;

  std::unordered_map<std::string, BlockID> memory_vector_block_ids_;

  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      quant_memory_vector_indexers_;

  std::unordered_map<std::string, BlockID> quant_memory_vector_block_ids_;

  std::unordered_map<std::string, std::vector<VectorColumnIndexer::Ptr>>
      vector_indexers_;

  std::unordered_map<std::string, std::vector<VectorColumnIndexer::Ptr>>
      quant_vector_indexers_;

  // index filter
  IndexFilter::Ptr filter_;

  const SegmentID segment_id_;
  std::string path_;
  std::string seg_path_;
  CollectionSchema::Ptr collection_schema_;
  mutable std::shared_ptr<const FetchProjection> default_fetch_projection_;
  SegmentMeta::Ptr segment_meta_;
  VersionManager::Ptr version_manager_;
  SegmentOptions options_{};

  IDMap::Ptr id_map_;
  DeleteStore::Ptr delete_store_;

  // Maps segment-local doc ID (array index) to global doc ID (stored value)
  // Sealed DDL generations share the immutable local-to-global mapping.
  // Only writers and initial load append IDs, before the mapping is shared.
  std::shared_ptr<std::vector<uint64_t>> doc_ids_;

  // Only valid for a read-only collection; queries never modify this flag.
  bool has_identity_doc_ids_{false};

  bool check_identity_doc_ids() const {
    for (size_t i = 0; i < doc_ids_->size(); ++i) {
      if ((*doc_ids_)[i] != i) return false;
    }
    return true;
  }

  PersistedBlocks<int> persist_block_offsets_;
  PersistedBlocks<BlockMeta> persist_block_metas_;

  std::atomic<uint64_t> doc_id_allocator_{0};
  // All generations of a physical segment draw from the same sequence.
  std::shared_ptr<std::atomic<uint64_t>> block_id_allocator_ =
      std::make_shared<std::atomic<uint64_t>>(0);

  struct ColumnChange : segment_detail::ColumnBlockPlan {
    SegmentMeta::Ptr original;
    std::vector<std::string> target_invert_columns;
  };
  std::unique_ptr<ColumnChange> column_change_;


  // WAL
  WalFilePtr wal_file_{nullptr};
  // Once the checkpoint is published, only removal may be retried.
  WalFilePtr retired_wal_{nullptr};

  bool sealed_{false};
  bool sealing_started_{false};
  WriterMode writer_mode_{WriterMode::Collection};

  // Single lock for all mutable segment state: doc_ids_, the forward stores,
  // the indexer maps, the column set and the block metadata. Write paths take
  // it exclusive, read accessors shared. Public entries lock; the *_unsafe
  // helpers and the memory-component rebuild assume the caller holds it.
  mutable std::shared_mutex seg_mtx_;

  static constexpr size_t INVALID_CHUNK_LAYOUT_ID =
      std::numeric_limits<size_t>::max();

  // Published as one snapshot. Sealed projections and read-only batch fetch
  // share the same ChunkedArrays, including independently chunked DDL columns.
  struct PersistedReadState {
    struct Column {
      std::shared_ptr<arrow::ChunkedArray> data;
      arrow::Result<ForwardColumn::Ptr> forward{ForwardColumn::Ptr{}};
      size_t fetch_layout{INVALID_CHUNK_LAYOUT_ID};
    };

    int64_t num_rows{0};
    // Sealed IPC: projections get owning views. Otherwise (a read-only
    // segment that still has a writing block) only batch fetch uses the state.
    bool owning_views{false};
    arrow::Result<IndexFilter::Ptr> deletion_filter{IndexFilter::Ptr{}};
    std::unordered_map<std::string, Column> columns;
    // Read-only batch fetch can locate all selected columns with one layout.
    std::vector<std::vector<uint64_t>> fetch_offsets;
    bool common_fetch_layout{false};
  };

  // Null when preparation is disabled or failed, or after close.
  PersistedReadStatePtr persisted_read_state_;
  // Set by close() under seg_mtx_. A missing read state alone does not mean
  // the segment is closed.
  bool closed_{false};
  bool close_flush_attempted_{false};
  bool need_destroyed_{false};

  // Inner classes
  class CombinedRecordBatchReader;
};

class SegmentImpl::CombinedRecordBatchReader : public arrow::RecordBatchReader {
 public:
  CombinedRecordBatchReader(
      std::vector<std::shared_ptr<arrow::RecordBatchReader>> readers,
      const std::vector<std::string> &columns);

  ~CombinedRecordBatchReader() override;

  std::shared_ptr<arrow::Schema> schema() const override;

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override;

 private:
  std::vector<std::shared_ptr<arrow::RecordBatchReader>> readers_;
  std::shared_ptr<arrow::Schema> projected_schema_;
  bool emit_segment_row_id_ = false;
  size_t current_reader_index_;
  uint64_t next_segment_row_id_to_emit_;
  int segment_row_id_output_col_index_ = -1;
};

////////////////////////////////////////////////////////////////////////////////////
// SegmentImpl implementation
////////////////////////////////////////////////////////////////////////////////////

bool SegmentImpl::SegmentIndexFilter::is_filtered(uint64_t id) const {
  auto impl = impl_.lock();
  if (!impl) return false;
  auto result = impl->get_global_doc_id(id);
  if (!result.has_value()) {
    return false;
  }
  uint64_t doc_id = result.value();
  if (delete_store_ && delete_store_->is_deleted(doc_id)) {
    return true;
  }
  return false;
}

Status SegmentImpl::Open(const SegmentOptions &options) {
  options_ = options;
  options_.enable_mmap_ = version_manager_->enable_mmap();

  filter_ =
      std::make_shared<SegmentIndexFilter>(delete_store_, shared_from_this());

  // load persist forward blocks
  auto s = load_persist_scalar_blocks();
  CHECK_RETURN_STATUS(s);

  auto writing_block = segment_meta_->writing_forward_block();
  if (!writing_block.has_value() && !options_.read_only_) {
    return Status::InternalError(
        "No writing block found when in writing mode.");
  }

  BlockID max_block_id = writing_block ? writing_block->id() : 0;
  for (const auto &block : segment_meta_->persisted_blocks()) {
    max_block_id = std::max(max_block_id, block.id());
  }
  block_id_allocator_->store(static_cast<uint64_t>(max_block_id) + 1);

  if (writing_block) {
    // Replay may install a WAL before the required offsets are ready. A
    // partially opened writer must never publish from its destructor.
    close_flush_attempted_ = true;
    s = recover();
    CHECK_RETURN_STATUS(s);
  } else {
    s = open_indexes();
    CHECK_RETURN_STATUS(s);
  }

  fresh_persist_block_offset();

  // The read state is an optimization. Failing to prepare it must not make
  // the segment unopenable; queries use locked fetch instead.
  publish_persisted_read_state();

  // All persisted doc IDs must be loaded before checking identity.
  if (options_.read_only_) {
    has_identity_doc_ids_ = check_identity_doc_ids();
  }

  close_flush_attempted_ = false;
  return Status::OK();
}

Status SegmentImpl::create(const SegmentOptions &options, uint64_t min_doc_id,
                           WriterMode mode) {
  writer_mode_ = mode;
  if (FileHelper::DirectoryExists(seg_path_)) {
    return Status::InternalError(
        "Segment create failed: segment path already "
        "exists [",
        seg_path_, "]");
  }
  if (!FileHelper::CreateDirectory(seg_path_)) {
    return Status::InternalError(
        "Segment create failed: unable to create "
        "segment directory [",
        seg_path_, "]");
  }
  // From mkdir through initialization, the destructor owns rollback.
  need_destroyed_ = true;
  options_ = options;
  filter_ =
      std::make_shared<SegmentIndexFilter>(delete_store_, shared_from_this());

  // init memory forward block
  auto allocated_block_id = allocate_block_id();
  if (!allocated_block_id) return allocated_block_id.error();
  auto block_id = *allocated_block_id;
  std::vector<std::string> columns{GLOBAL_DOC_ID, USER_ID};
  std::vector<std::string> schema_forward_fields =
      collection_schema_->forward_field_names();
  columns.insert(columns.end(), schema_forward_fields.begin(),
                 schema_forward_fields.end());

  segment_meta_->set_writing_forward_block(
      {block_id, BlockType::SCALAR, min_doc_id, min_doc_id, 0, columns});
  auto vector_fields = collection_schema_->vector_fields();
  for (auto &field : vector_fields) {
    if (field->index_params()->type() == IndexType::FLAT) {
      segment_meta_->add_indexed_vector_field(field->name());
    }
  }
  auto s = load_scalar_index_blocks(true);
  CHECK_RETURN_STATUS(s);

  s = open_fts_indexers(true);
  CHECK_RETURN_STATUS(s);

  doc_id_allocator_.store(min_doc_id);
  need_destroyed_ = false;

  return Status::OK();
}

Status SegmentImpl::close() {
  // Exclusive: flush() below rewrites the stores readers read; destroy()
  // reaches here without the lock.
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  if (closed_) return Status::OK();
  closed_ = true;
  persisted_read_state_.reset();
  if (!close_flush_attempted_ && (wal_file_ || retired_wal_)) {
    close_flush_attempted_ = true;
    flush_unsafe(false);
  }
  if (invert_indexers_) {
    invert_indexers_.reset();
  }
  close_fts_indexers();
  // Persisted handles may also belong to another schema generation or an
  // active vector reader. The last handle owner closes the index.
  vector_indexers_.clear();
  quant_vector_indexers_.clear();
  for (const auto &[name, indexer] : memory_vector_indexers_) {
    indexer->close();
  }
  memory_vector_indexers_.clear();
  for (const auto &[name, indexer] : quant_memory_vector_indexers_) {
    indexer->close();
  }
  quant_memory_vector_indexers_.clear();

  // Release forward stores and wal so their file handles/mappings are
  // dropped before destruction removes the segment directory (on Windows
  // open/mapped files cannot be deleted).
  persist_stores_.clear();
  memory_store_.reset();
  if (wal_file_) {
    wal_file_->close();
    wal_file_.reset();
  }

  return Status::OK();
}

SegmentID SegmentImpl::id() const {
  return segment_id_;
}

SegmentMeta::Ptr SegmentImpl::meta() const {
  std::shared_lock lock(seg_mtx_);
  // dump() seals writes before the collection has published the segment.
  // Until the writing block is gone, callers need an independent snapshot.
  if (segment_meta_->has_writing_forward_block()) {
    return std::make_shared<SegmentMeta>(*segment_meta_);
  }
  return segment_meta_;
}

bool SegmentImpl::vector_indexed(const std::string &column) const {
  std::shared_lock lock(seg_mtx_);
  return segment_meta_->vector_indexed(column);
}

void SegmentImpl::doc_id_range(uint64_t *min_id, uint64_t *max_id) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  *min_id = segment_meta_->min_doc_id();
  *max_id = segment_meta_->max_doc_id();
}

uint64_t SegmentImpl::doc_count_snapshot() const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  return segment_meta_->doc_count();
}

uint64_t SegmentImpl::doc_count(const IndexFilter::Ptr filter) {
  uint64_t doc_count = doc_ids_->size();
  if (filter) {
    for (const auto &doc_id : *doc_ids_) {
      if (filter->is_filtered(doc_id)) {
        doc_count--;
      }
    }
  }

  return doc_count;
}

bool SegmentImpl::has_record() {
  return doc_count() > 0 || (wal_file_ != nullptr && wal_file_->has_record());
}

template <typename T>
struct IsVector : std::false_type {};

template <typename T, typename A>
struct IsVector<std::vector<T, A>> : std::true_type {};

template <typename ValueType>
Status SegmentImpl::insert_scalar(InvertedColumnIndexer::Ptr &indexer,
                                  const Doc &doc,
                                  const FieldSchema::Ptr &field) {
  auto value = doc.get<ValueType>(field->name());
  auto segment_doc_id = doc_ids_->size();
  if (value.has_value()) {
    if constexpr (std::is_same_v<ValueType, std::vector<bool>>) {
      return indexer->insert(segment_doc_id, value.value());
    } else if constexpr (std::is_same_v<ValueType, std::vector<std::string>>) {
      return indexer->insert(segment_doc_id, value.value());
    } else if constexpr (IsVector<ValueType>::value) {
      const auto &vec = value.value();
      std::string value_str(
          reinterpret_cast<const char *>(vec.data()),
          vec.size() * sizeof(typename ValueType::value_type));
      return indexer->insert(segment_doc_id, value_str);
    } else if constexpr (std::is_same_v<ValueType, std::string>) {
      const ValueType &val = value.value();
      return indexer->insert(segment_doc_id, val);
    } else if constexpr (std::is_same_v<ValueType, bool>) {
      const ValueType &val = value.value();
      return indexer->insert(segment_doc_id, val);
    } else {
      const ValueType &val = value.value();
      std::string value_str(reinterpret_cast<const char *>(&val),
                            sizeof(ValueType));
      return indexer->insert(segment_doc_id, value_str);
    }
  } else {
    return indexer->insert_null(segment_doc_id);
  }
  return Status::OK();
}

template <typename ValueType>
Status SegmentImpl::insert_vector(VectorColumnIndexer::Ptr &indexer,
                                  const Doc &doc,
                                  const FieldSchema::Ptr &field) {
  auto value = doc.get<ValueType>(field->name());
  if (value.has_value()) {
    vector_column_params::VectorData vector_data;
    if constexpr (std::is_same_v<ValueType,
                                 std::pair<std::vector<uint32_t>,
                                           std::vector<float16_t>>>) {
      const std::vector<uint32_t> &sparse_indices = value.value().first;
      const std::vector<float16_t> &sparse_value = value.value().second;
      vector_data.vector = vector_column_params::SparseVector{
          (uint32_t)sparse_indices.size(), (void *)sparse_indices.data(),
          (void *)sparse_value.data()};
    } else if constexpr (std::is_same_v<ValueType,
                                        std::pair<std::vector<uint32_t>,
                                                  std::vector<float>>>) {
      const std::vector<uint32_t> &sparse_indices = value.value().first;
      const std::vector<float> &sparse_value = value.value().second;
      vector_data.vector = vector_column_params::SparseVector{
          (uint32_t)sparse_indices.size(), (void *)sparse_indices.data(),
          (void *)sparse_value.data()};
    } else {
      vector_data.vector =
          vector_column_params::DenseVector{value.value().data()};
    }

    auto &mem_block_meta = segment_meta_->writing_forward_block().value();
    auto &block_doc_id = mem_block_meta.doc_count_;

    return indexer->insert(vector_data, block_doc_id);
  } else {
    LOG_WARN("Field %s not found or is null for doc: %s", field->name().c_str(),
             doc.to_detail_string().c_str());
  }
  return Status::OK();
}

Status SegmentImpl::insert_scalar_indexer(Doc &doc) {
  for (const auto &field : collection_schema_->forward_fields()) {
    auto index_type = field->index_type();
    if (index_type != IndexType::INVERT) {
      continue;
    }
    auto indexer = get_scalar_indexer(field->name());
    if (!indexer) {
      return Status::InternalError("Field ", field->name(), " indexer is null");
    }
    Status status;
    auto data_type = field->data_type();
    switch (field->data_type()) {
      case DataType::BINARY: {
        status = insert_scalar<std::string>(indexer, doc, field);
        break;
      }
      case DataType::STRING: {
        status = insert_scalar<std::string>(indexer, doc, field);
        break;
      }
      case DataType::BOOL:
        status = insert_scalar<bool>(indexer, doc, field);
        break;
      case DataType::INT32:
        status = insert_scalar<int32_t>(indexer, doc, field);
        break;
      case DataType::INT64:
        status = insert_scalar<int64_t>(indexer, doc, field);
        break;
      case DataType::UINT32:
        status = insert_scalar<uint32_t>(indexer, doc, field);
        break;
      case DataType::UINT64:
        status = insert_scalar<uint64_t>(indexer, doc, field);
        break;
      case DataType::FLOAT:
        status = insert_scalar<float>(indexer, doc, field);
        break;
      case DataType::DOUBLE:
        status = insert_scalar<double>(indexer, doc, field);
        break;
      case DataType::ARRAY_BINARY:
        status = insert_scalar<std::vector<std::string>>(indexer, doc, field);
        break;
      case DataType::ARRAY_STRING:
        status = insert_scalar<std::vector<std::string>>(indexer, doc, field);
        break;
      case DataType::ARRAY_BOOL:
        status = insert_scalar<std::vector<bool>>(indexer, doc, field);
        break;
      case DataType::ARRAY_INT32:
        status = insert_scalar<std::vector<int32_t>>(indexer, doc, field);
        break;
      case DataType::ARRAY_INT64:
        status = insert_scalar<std::vector<int64_t>>(indexer, doc, field);
        break;
      case DataType::ARRAY_UINT32:
        status = insert_scalar<std::vector<uint32_t>>(indexer, doc, field);
        break;
      case DataType::ARRAY_UINT64:
        status = insert_scalar<std::vector<uint64_t>>(indexer, doc, field);
        break;
      case DataType::ARRAY_FLOAT:
        status = insert_scalar<std::vector<float>>(indexer, doc, field);
        break;
      case DataType::ARRAY_DOUBLE:
        status = insert_scalar<std::vector<double>>(indexer, doc, field);
        break;
      default:
        status = Status::InternalError("unsupport data type ",
                                       DataTypeCodeBook::AsString(data_type));
    }
    if (!status.ok()) {
      LOG_ERROR("insert scalar failed[%s]", status.message().c_str());
      return status;
    }
  }
  return Status::OK();
}

// Global quantizers train during optimize. Other quantized fields need both
// the raw and quantized blocks as soon as the writer receives its first row.
static bool NeedsQuantizedWriter(QuantizeType type) {
  return type != QuantizeType::UNDEFINED &&
         type != QuantizeType::UNIFORM_UINT7 &&
         type != QuantizeType::UNIFORM_UINT8 &&
         type != QuantizeType::UNIFORM_UINT4 && type != QuantizeType::PQ;
}

Status SegmentImpl::insert_vector_indexer(Doc &doc) {
  for (const auto &field : collection_schema_->vector_fields()) {
    std::vector<VectorColumnIndexer::Ptr> indexers;
    auto m_indexer = get_memory_vector_indexer(field->name());
    if (!m_indexer) {
      LOG_ERROR("vector indexer not found for field %s", field->name().c_str());
      return Status::InternalError("vector indexer not found for field: ",
                                   field->name());
    }
    indexers.push_back(m_indexer);
    auto vector_index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());
    if (NeedsQuantizedWriter(vector_index_params->quantize_type())) {
      m_indexer = get_memory_quant_vector_indexer(field->name());
      if (!m_indexer) {
        LOG_ERROR("quant vector indexer not found for field %s",
                  field->name().c_str());
        return Status::InternalError(
            "quant vector indexer not found for field: ", field->name());
      }
      indexers.push_back(m_indexer);
    }

    for (auto indexer : indexers) {
      Status status;
      auto data_type = field->data_type();
      switch (data_type) {
        case DataType::VECTOR_BINARY32:
          status = insert_vector<std::vector<uint32_t>>(indexer, doc, field);
          break;
        case DataType::VECTOR_BINARY64:
          status = insert_vector<std::vector<uint64_t>>(indexer, doc, field);
          break;
        case DataType::VECTOR_FP16:
          status = insert_vector<std::vector<float16_t>>(indexer, doc, field);
          break;
        case DataType::VECTOR_FP32:
          status = insert_vector<std::vector<float>>(indexer, doc, field);
          break;
        case DataType::VECTOR_FP64:
          status = insert_vector<std::vector<double>>(indexer, doc, field);
          break;
        // case DataType::VECTOR_INT4:
        //   status = InsertVector<std::vector<int8_t>>(indexer, doc, field);
        //   break;
        case DataType::VECTOR_INT8:
          status = insert_vector<std::vector<int8_t>>(indexer, doc, field);
          break;
        case DataType::VECTOR_INT16:
          status = insert_vector<std::vector<int16_t>>(indexer, doc, field);
          break;
        case DataType::SPARSE_VECTOR_FP16:
          status = insert_vector<
              std::pair<std::vector<uint32_t>, std::vector<float16_t>>>(
              indexer, doc, field);
          break;
        case DataType::SPARSE_VECTOR_FP32:
          status = insert_vector<
              std::pair<std::vector<uint32_t>, std::vector<float>>>(indexer,
                                                                    doc, field);
          break;
        default:
          status = Status::InvalidArgument(
              "unsupport data type", DataTypeCodeBook::AsString(data_type));
      }
      if (!status.ok()) {
        LOG_ERROR("insert vector failed[%s]", status.message().c_str());
        return status;
      }
    }
  }
  return Status::OK();
}

Status SegmentImpl::internal_insert(Doc &doc, uint64_t previous_id) {
  uint64_t g_doc_id = doc_id_allocator_.fetch_add(1);
  doc.set_doc_id(g_doc_id);

  // init writing memory components
  if (!memory_store_) {
    auto s = init_memory_components();
    CHECK_RETURN_STATUS(s);
  }

  // write idmap
  auto s = id_map_->upsert(doc.pk_ref(), g_doc_id);
  CHECK_RETURN_STATUS(s);
  if (previous_id != INVALID_DOC_ID) {
    delete_store_->mark_deleted(previous_id);
  }

  // write forward
  s = memory_store_->insert(doc);
  CHECK_RETURN_STATUS(s);

  // write scalar index
  s = insert_scalar_indexer(doc);
  if (!s.ok() && s.code() != StatusCode::ALREADY_EXISTS) {
    return s;
  }
  // write FTS index
  s = insert_fts_indexer(doc);
  CHECK_RETURN_STATUS(s);
  // write vector index
  s = insert_vector_indexer(doc);
  if (!s.ok() && s != Status::AlreadyExists()) {
    return s;
  }

  auto &mem_block = segment_meta_->writing_forward_block().value();
  mem_block.max_doc_id_ = g_doc_id;
  mem_block.doc_count_ = mem_block.doc_count_ + 1;

  doc_ids_->push_back(g_doc_id);

  return Status::OK();
}

Status SegmentImpl::internal_update(Doc &doc) {
  return internal_insert(doc, doc.doc_id());
}

Status SegmentImpl::internal_delete(const Doc &doc) {
  delete_store_->mark_deleted(doc.doc_id());
  id_map_->remove(doc.pk_ref());
  return Status::OK();
}

Status SegmentImpl::insert(Doc &doc) {
  std::lock_guard lock(seg_mtx_);
  if (sealed_ || sealing_started_) {
    return Status::NotSupported("Segment has been dumped.");
  }

  uint64_t existing_id;
  auto s = id_map_->get(doc.pk_ref(), &existing_id);
  CHECK_RETURN_STATUS(s);
  if (existing_id != INVALID_DOC_ID) {
    return Status::AlreadyExists("doc with id '", doc.pk_ref(),
                                 "' already exists");
  }

  doc.set_operator(Operator::INSERT);

  // append WAL
  s = append_wal(doc);
  CHECK_RETURN_STATUS(s);

  return internal_insert(doc);
}

Status SegmentImpl::update(Doc &doc, uint64_t previous_id) {
  std::lock_guard lock(seg_mtx_);
  if (sealed_ || sealing_started_) {
    return Status::NotSupported("Segment has been dumped.");
  }
  if (previous_id == INVALID_DOC_ID) {
    auto s = id_map_->get(doc.pk_ref(), &previous_id);
    CHECK_RETURN_STATUS(s);
    if (previous_id == INVALID_DOC_ID) {
      return Status::NotFound("doc with id '", doc.pk_ref(), "' not found");
    }
  }

  doc.set_doc_id(previous_id);
  doc.set_operator(Operator::UPDATE);

  // append WAL
  auto s = append_wal(doc);
  CHECK_RETURN_STATUS(s);

  return internal_update(doc);
}

Status SegmentImpl::upsert(Doc &doc) {
  std::lock_guard lock(seg_mtx_);
  if (sealed_ || sealing_started_) {
    return Status::NotSupported("Segment has been dumped.");
  }

  uint64_t previous_id;
  auto s = id_map_->get(doc.pk_ref(), &previous_id);
  CHECK_RETURN_STATUS(s);

  // The ID map may already contain the new ID when this WAL is replayed.
  const bool replacing = previous_id != INVALID_DOC_ID;
  const auto input_id = doc.doc_id();
  if (replacing) {
    doc.set_doc_id(previous_id);
  }
  doc.set_operator(replacing ? Operator::UPDATE : Operator::INSERT);
  s = append_wal(doc);
  doc.set_operator(Operator::UPSERT);
  if (!s.ok()) {
    doc.set_doc_id(input_id);
    return s;
  }

  return replacing ? internal_update(doc) : internal_insert(doc);
}

Status SegmentImpl::Delete(const std::string &pk) {
  std::lock_guard lock(seg_mtx_);
  if (sealed_ || sealing_started_) {
    return Status::NotSupported("Segment has been dumped.");
  }

  uint64_t g_doc_id;
  auto s = id_map_->get(pk, &g_doc_id);
  CHECK_RETURN_STATUS(s);
  if (g_doc_id == INVALID_DOC_ID) {
    return Status::NotFound("primary key: ", pk, " not found");
  }
  if (delete_store_->is_deleted(g_doc_id)) {
    return Status::NotFound("primary key: ", pk, " g_doc_id: ", g_doc_id,
                            " already deleted");
  }

  Doc mutable_doc;
  mutable_doc.set_pk(pk);
  mutable_doc.set_doc_id(g_doc_id);
  mutable_doc.set_operator(Operator::DELETE);

  // append WAL
  s = append_wal(mutable_doc);
  CHECK_RETURN_STATUS(s);

  return internal_delete(mutable_doc);
}

// Note: Here we have no way to determine if g_doc_id is valid
Status SegmentImpl::Delete(uint64_t g_doc_id) {
  std::lock_guard lock(seg_mtx_);
  if (sealed_ || sealing_started_) {
    return Status::NotSupported("Segment has been dumped.");
  }
  if (delete_store_->is_deleted(g_doc_id)) {
    return Status::NotFound("g_doc_id:", g_doc_id, " already deleted");
  }

  Doc mutable_doc;
  mutable_doc.set_doc_id(g_doc_id);
  mutable_doc.set_operator(Operator::DELETE);

  // append WAL
  auto s = append_wal(mutable_doc);
  CHECK_RETURN_STATUS(s);
  return internal_delete(mutable_doc);
}


std::vector<std::string> SegmentImpl::fetch_columns(
    const std::optional<std::vector<std::string>> &output_fields) const {
  std::vector<std::string> forward_columns;
  forward_columns.push_back(GLOBAL_DOC_ID);
  forward_columns.push_back(USER_ID);
  if (!output_fields.has_value()) {
    // No output_fields specified: return all forward fields
    for (const auto &field : collection_schema_->forward_fields()) {
      forward_columns.push_back(field->name());
    }
  } else {
    // output_fields specified: only return requested fields that exist
    const auto &requested = *output_fields;
    std::unordered_set<std::string> requested_set(requested.begin(),
                                                  requested.end());
    for (const auto &field : collection_schema_->forward_fields()) {
      if (requested_set.count(field->name())) {
        forward_columns.push_back(field->name());
      }
    }
  }

  return forward_columns;
}

bool SegmentImpl::build_fetch_projection(
    const std::optional<std::vector<std::string>> &output_fields,
    FetchProjection &projection) const {
  projection.columns = fetch_columns(output_fields);
  const auto &forward_columns = projection.columns;

  // Build result schema
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (size_t i = 0; i < forward_columns.size(); ++i) {
    const auto &col = forward_columns[i];
    if (col == GLOBAL_DOC_ID) {
      fields.push_back(arrow::field(GLOBAL_DOC_ID, arrow::uint64()));
    } else if (col == USER_ID) {
      fields.push_back(arrow::field(USER_ID, arrow::utf8()));
    } else {
      auto *field = collection_schema_->get_field(col);
      std::shared_ptr<arrow::Field> arrow_field;
      auto status = ConvertFieldSchemaToArrowField(field, &arrow_field);
      if (!status.ok()) {
        LOG_ERROR("Convert field schema failed: %s",
                  field->to_string().c_str());
        return false;
      }
      fields.push_back(std::move(arrow_field));
    }
  }
  projection.schema = std::make_shared<arrow::Schema>(fields);

  return true;
}

std::shared_ptr<const SegmentImpl::FetchProjection>
SegmentImpl::default_fetch_projection() const {
  // Fetch holds seg_mtx_ shared and schema changes invalidate under its
  // exclusive lock. Concurrent readers can publish equivalent projections.
  auto cached = std::atomic_load_explicit(&default_fetch_projection_,
                                          std::memory_order_acquire);
  if (cached) return cached;
  auto built = std::make_shared<FetchProjection>();
  if (!build_fetch_projection(std::nullopt, *built)) return nullptr;
  std::shared_ptr<const FetchProjection> result = std::move(built);
  std::atomic_store_explicit(&default_fetch_projection_, result,
                             std::memory_order_release);
  return result;
}

void SegmentImpl::invalidate_fetch_projection() {
  std::atomic_store_explicit(&default_fetch_projection_,
                             std::shared_ptr<const FetchProjection>{},
                             std::memory_order_release);
}

Doc::Ptr SegmentImpl::fetch_direct_doc_unsafe(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &schema, int row) const {
  const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
  const auto &offsets = get_persist_block_offsets(BlockType::SCALAR);
  if (row < 0 || blocks.empty() || blocks.size() != offsets.size() ||
      blocks.size() != persist_stores_.size())
    return nullptr;
  // calculate_block_offsets() builds cumulative scalar offsets. The size
  // check above excludes layouts where blocks without the anchor column were
  // skipped. A single-row Fetch only needs to validate its selected block.
  const auto end = std::upper_bound(offsets.begin(), offsets.end(), row);
  if (end == offsets.begin()) return nullptr;
  const size_t i = end - offsets.begin() - 1;
  if (static_cast<uint64_t>(row - offsets[i]) >= blocks[i].doc_count_)
    return nullptr;
  // Keep this metadata check: a dropped/re-added column can still be present
  // in an old physical file while being absent from this block logically.
  for (const auto &column : columns) {
    if (!blocks[i].contain_column(column)) return nullptr;
  }
  auto *store =
      dynamic_cast<BufferPoolForwardStore *>(persist_stores_[i].get());
  return store ? store->fetch_doc(columns, schema, row - offsets[i],
                                  (*doc_ids_)[row])
               : nullptr;
}

Doc::Ptr SegmentImpl::fetch(
    uint64_t g_doc_id,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) {
  // Shared so concurrent Fetch calls do not serialize.
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);

  if (g_doc_id > segment_meta_->max_doc_id()) {
    LOG_ERROR("g_doc_id[%zu] not exist in segment[%d] ", (size_t)g_doc_id,
              id());
    return nullptr;
  }

  int segment_doc_id = 0;
  auto it = std::lower_bound(doc_ids_->begin(), doc_ids_->end(), g_doc_id);
  if (it != doc_ids_->end() && *it == g_doc_id) {
    segment_doc_id = static_cast<int>(std::distance(doc_ids_->begin(), it));
  } else {
    LOG_ERROR(
        "g_doc_id[%zu] not found in doc_ids_[%zu], min_doc_id[%zu] "
        "max_doc_id[%zu], meta[%s]",
        (size_t)g_doc_id, doc_ids_->size(), (size_t)doc_ids_->front(),
        (size_t)doc_ids_->back(), segment_meta_->to_string_formatted().c_str());
    return nullptr;
  }

  FetchProjection local_projection;
  std::shared_ptr<const FetchProjection> cached_projection;
  const FetchProjection *projection;
  if (!output_fields.has_value()) {
    cached_projection = default_fetch_projection();
    if (!cached_projection) return nullptr;
    projection = cached_projection.get();
  } else {
    if (!build_fetch_projection(output_fields, local_projection))
      return nullptr;
    projection = &local_projection;
  }
  const auto &forward_columns = projection->columns;
  const auto &result_schema = projection->schema;

  if (!include_vector && !options_.enable_mmap_) {
    if (auto doc = fetch_direct_doc_unsafe(forward_columns, result_schema,
                                           segment_doc_id)) {
      return doc;
    }
  }

  // fetch forward columns
  auto exec_batch = fetch_exec_unsafe(forward_columns, segment_doc_id);
  if (!exec_batch) {
    LOG_ERROR("Fetch failed, doc_id: %zu", (size_t)g_doc_id);
    return nullptr;
  }
  if (exec_batch->length != 1) {
    LOG_ERROR("Fetch failed, doc_id: %zu, num_rows: %zu != 1", (size_t)g_doc_id,
              (size_t)exec_batch->length);
    return nullptr;
  }

  if (exec_batch->num_values() != (int)forward_columns.size()) {
    LOG_ERROR("table column size error, expect %zu, actual %d",
              forward_columns.size(), exec_batch->num_values());
    return nullptr;
  }

  auto doc = std::make_shared<Doc>();

  // column 0 is the global doc_id
  if (auto doc_id_scalar = std::static_pointer_cast<arrow::Int64Scalar>(
          (*exec_batch)[0].scalar())) {
    doc->set_doc_id(doc_id_scalar->value);
  } else {
    LOG_ERROR("Global doc id scalar is not of int64 type");
    return nullptr;
  }

  // column 1 is the uid(pk)
  if (auto str_scalar = std::dynamic_pointer_cast<arrow::StringScalar>(
          (*exec_batch)[1].scalar())) {
    doc->set_pk(std::string(str_scalar->view()));
  } else {
    LOG_ERROR("Primary key scalar is not of string type");
    return nullptr;
  }

  // other forward columns
  for (int col_idx = 2; col_idx < exec_batch->num_values(); ++col_idx) {
    auto column_name = forward_columns[col_idx];
    auto column = result_schema->GetFieldByName(column_name);
    auto &column_scalar = (*exec_batch)[col_idx].scalar();
    if (column_scalar == nullptr || column_scalar->is_valid == false) {
      continue;
    }
    switch (column->type()->id()) {
      case arrow::Type::STRING: {
        auto str_scalar =
            std::dynamic_pointer_cast<arrow::StringScalar>(column_scalar);
        doc->set(column_name, std::string(str_scalar->view()));
        break;
      }
      case arrow::Type::INT32: {
        auto int32_scalar =
            std::dynamic_pointer_cast<arrow::Int32Scalar>(column_scalar);
        doc->set(column_name, int32_scalar->value);
        break;
      }
      case arrow::Type::INT64: {
        auto int64_scalar =
            std::dynamic_pointer_cast<arrow::Int64Scalar>(column_scalar);
        doc->set(column_name, int64_scalar->value);
        break;
      }
      case arrow::Type::UINT32: {
        auto uint32_scalar =
            std::dynamic_pointer_cast<arrow::UInt32Scalar>(column_scalar);
        doc->set(column_name, uint32_scalar->value);
        break;
      }
      case arrow::Type::UINT64: {
        auto uint64_scalar =
            std::dynamic_pointer_cast<arrow::UInt64Scalar>(column_scalar);
        doc->set(column_name, uint64_scalar->value);
        break;
      }
      case arrow::Type::DOUBLE: {
        auto double_scalar =
            std::dynamic_pointer_cast<arrow::DoubleScalar>(column_scalar);
        doc->set(column_name, double_scalar->value);
        break;
      }
      case arrow::Type::FLOAT: {
        auto float_scalar =
            std::dynamic_pointer_cast<arrow::FloatScalar>(column_scalar);
        doc->set(column_name, float_scalar->value);
        break;
      }
      case arrow::Type::BOOL: {
        auto bool_scalar =
            std::dynamic_pointer_cast<arrow::BooleanScalar>(column_scalar);
        doc->set(column_name, bool_scalar->value);
        break;
      }
      case arrow::Type::BINARY: {
        auto binary_scalar =
            std::dynamic_pointer_cast<arrow::BinaryScalar>(column_scalar);
        doc->set(column_name, std::string(binary_scalar->view()));
        break;
      }
      case arrow::Type::LIST: {
        auto list_scalar =
            std::dynamic_pointer_cast<arrow::ListScalar>(column_scalar);
        if (list_scalar && list_scalar->value) {
          auto list_type =
              std::dynamic_pointer_cast<arrow::ListType>(column->type());
          if (list_type) {
            // Element array type is guaranteed by value_type.
            const arrow::Array *values = list_scalar->value.get();
            switch (list_type->value_type()->id()) {
              case arrow::Type::BOOL:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::BooleanArray, bool>(
                             static_cast<const arrow::BooleanArray *>(values)));
                break;
              case arrow::Type::INT32:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::Int32Array, int32_t>(
                             static_cast<const arrow::Int32Array *>(values)));
                break;
              case arrow::Type::INT64:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::Int64Array, int64_t>(
                             static_cast<const arrow::Int64Array *>(values)));
                break;
              case arrow::Type::UINT32:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::UInt32Array, uint32_t>(
                             static_cast<const arrow::UInt32Array *>(values)));
                break;
              case arrow::Type::UINT64:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::UInt64Array, uint64_t>(
                             static_cast<const arrow::UInt64Array *>(values)));
                break;
              case arrow::Type::FLOAT:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::FloatArray, float>(
                             static_cast<const arrow::FloatArray *>(values)));
                break;
              case arrow::Type::DOUBLE:
                doc->set(column_name,
                         ExtractTypedArrayValues<arrow::DoubleArray, double>(
                             static_cast<const arrow::DoubleArray *>(values)));
                break;
              case arrow::Type::STRING:
                doc->set(
                    column_name,
                    ExtractTypedArrayValues<arrow::StringArray, std::string>(
                        static_cast<const arrow::StringArray *>(values)));
                break;
              case arrow::Type::BINARY:
                doc->set(
                    column_name,
                    ExtractTypedArrayValues<arrow::BinaryArray, std::string>(
                        static_cast<const arrow::BinaryArray *>(values)));
                break;
              default:
                LOG_WARN("Unsupported list element type: %s",
                         list_type->value_type()->ToString().c_str());
                break;
            }
          }
        }
        break;
      }
      default:
        LOG_ERROR("Unsupported type: %s", column_name.c_str());
        break;
    }
  }

  // fetch vector
  if (!include_vector) {
    return doc;
  }
  for (const auto &field : collection_schema_->vector_fields()) {
    int block_idx = find_persist_block_id(BlockType::VECTOR_INDEX,
                                          segment_doc_id, field->name());
    if (block_idx != -1) {
      const auto &block_offsets =
          get_persist_block_offsets(BlockType::VECTOR_INDEX, field->name());
      auto block_offset = block_offsets[block_idx];
      auto block_doc_id = segment_doc_id - block_offset;

      auto column_name = field->name();
      auto iter = vector_indexers_.find(column_name);
      if (iter != vector_indexers_.end()) {
        const auto &vector_indexers = iter->second;
        if (block_idx >= (int)vector_indexers.size()) {
          LOG_ERROR("block_idx[%d] out of range[%lu]", block_idx,
                    vector_indexers.size());
          continue;
        }
        auto vector_indexer = vector_indexers[block_idx];
        auto fetch_result = vector_indexer->fetch(block_doc_id);
        if (!fetch_result) {
          LOG_ERROR(
              "vector indexer fetch failed, block_doc_id: %d, block_idx: %d, "
              "segment_doc_id: %d",
              block_doc_id, block_idx, segment_doc_id);
          return nullptr;
        }
        const auto &vector_buffer = fetch_result.value();
        auto status =
            ConvertVectorDataBufferToDocField(field, vector_buffer, doc.get());
        if (!status.ok()) {
          LOG_ERROR("convert vector data buffer to doc field failed %s",
                    status.message().c_str());
        }
      }

    } else {
      if (segment_meta_->has_writing_forward_block()) {
        const auto &p_block_offsets =
            get_persist_block_offsets(BlockType::VECTOR_INDEX, field->name());
        const auto &p_block_metas =
            get_persist_block_metas(BlockType::VECTOR_INDEX, field->name());
        auto mem_block_offset =
            p_block_offsets.empty()
                ? 0
                : p_block_offsets.back() + p_block_metas.back().doc_count_;
        int block_doc_id = segment_doc_id - mem_block_offset;
        auto column_name = field->name();
        auto iter = memory_vector_indexers_.find(column_name);
        if (iter != memory_vector_indexers_.end()) {
          auto vector_indexer = iter->second;
          auto fetch_result = vector_indexer->fetch(block_doc_id);
          if (!fetch_result.has_value()) {
            LOG_ERROR(
                "vector indexer fetch failed, column: %s, doc_count: %lu, "
                "mem_block_offset: %d, block_doc_id: %d",
                field->name().c_str(), vector_indexer->doc_count(),
                mem_block_offset, block_doc_id);
            continue;
          }
          const auto &vector_buffer = fetch_result.value();
          auto status = ConvertVectorDataBufferToDocField(field, vector_buffer,
                                                          doc.get());
          if (!status.ok()) {
            LOG_ERROR("convert vector data buffer to doc field failed %s",
                      status.message().c_str());
          }
        }
      } else {
        LOG_ERROR("Can't find vector block for g_doc_id: %zu",
                  (size_t)g_doc_id);
      }
    }
  }

  return doc;
}

DocPtrList SegmentImpl::fetch_batch(
    const std::vector<uint64_t> &doc_ids,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) {
  if (include_vector || doc_ids.size() < 2) {
    return Segment::fetch_batch(doc_ids, output_fields, include_vector);
  }
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  auto fallback = [&]() {
    lock.unlock();
    return Segment::fetch_batch(doc_ids, output_fields, include_vector);
  };
  const auto columns = fetch_columns(output_fields);
  // Separate column files retain the existing reconstruction and error
  // semantics. Shared row layouts can use a single batched table read.
  auto shared_layout = [&](const BlockMeta &block) {
    size_t present = 0;
    for (const auto &column : columns) {
      present += block.contain_column(column);
    }
    return present == 0 || present == columns.size();
  };
  for (const auto &block : get_persist_block_metas(BlockType::SCALAR)) {
    if (!shared_layout(block)) return fallback();
  }
  if (segment_meta_->has_writing_forward_block() &&
      !shared_layout(segment_meta_->writing_forward_block().value())) {
    return fallback();
  }

  DocPtrList result(doc_ids.size());
  std::vector<int> rows;
  std::vector<size_t> positions;
  rows.reserve(doc_ids.size());
  positions.reserve(doc_ids.size());
  for (size_t pos = 0; pos < doc_ids.size(); ++pos) {
    auto it =
        std::lower_bound(doc_ids_->begin(), doc_ids_->end(), doc_ids[pos]);
    if (it == doc_ids_->end() || *it != doc_ids[pos]) continue;
    rows.push_back(static_cast<int>(it - doc_ids_->begin()));
    positions.push_back(pos);
  }
  if (rows.empty()) return result;
  auto table = fetch_unsafe(columns, rows);
  if (!table || table->num_rows() != static_cast<int64_t>(rows.size()) ||
      table->num_columns() != static_cast<int>(columns.size()) ||
      !table->Validate().ok()) {
    return fallback();
  }
  DocPtrList docs(rows.size());
  for (auto &doc : docs) doc = std::make_shared<Doc>();
  for (size_t col = 0; col < columns.size(); ++col) {
    const auto &name = columns[col];
    if (table->field(col)->name() != name) return fallback();
    size_t offset = 0;
    for (const auto &chunk : table->column(col)->chunks()) {
      if (name == GLOBAL_DOC_ID) {
        auto ids = std::dynamic_pointer_cast<arrow::UInt64Array>(chunk);
        if (!ids || ids->null_count() != 0) return fallback();
        for (int64_t row = 0; row < ids->length(); ++row) {
          docs[offset + row]->set_doc_id(ids->Value(row));
        }
      } else if (name == USER_ID) {
        auto pks = std::dynamic_pointer_cast<arrow::StringArray>(chunk);
        if (!pks || pks->null_count() != 0) return fallback();
        for (int64_t row = 0; row < pks->length(); ++row) {
          docs[offset + row]->set_pk(std::string(pks->GetView(row)));
        }
      } else {
        auto *field = collection_schema_->get_field(name);
        if (!field || !ConvertArrowColumnToDocFields(chunk.get(), *field,
                                                     docs.begin() + offset)
                           .ok()) {
          return fallback();
        }
      }
      offset += chunk->length();
    }
  }
  for (size_t row = 0; row < rows.size(); ++row) {
    result[positions[row]] = std::move(docs[row]);
  }
  return result;
}

CombinedVectorColumnIndexer::Ptr SegmentImpl::get_combined_vector_indexer(
    const std::string &field_name) const {
  // Shared: finish_memory_components() migrates entries between these maps.
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  std::vector<VectorColumnIndexer::Ptr> indexers;
  auto iter = vector_indexers_.find(field_name);
  if (iter != vector_indexers_.end()) {
    indexers = iter->second;
  }
  auto m_iter = memory_vector_indexers_.find(field_name);
  if (m_iter != memory_vector_indexers_.end()) {
    indexers.push_back(m_iter->second);
  }

  auto field = collection_schema_->get_field(field_name);
  auto vector_index_params =
      std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());
  MetricType metric_type = vector_index_params->metric_type();
  auto blocks = get_persist_block_metas(BlockType::VECTOR_INDEX, field_name);

  auto normal_indexers = indexers;
  return std::make_shared<CombinedVectorColumnIndexer>(
      indexers, normal_indexers, *field, *segment_meta_, std::move(blocks),
      metric_type);
}

CombinedVectorColumnIndexer::Ptr SegmentImpl::get_quant_combined_vector_indexer(
    const std::string &field_name) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  std::vector<VectorColumnIndexer::Ptr> indexers;
  auto iter = quant_vector_indexers_.find(field_name);
  if (iter != quant_vector_indexers_.end()) {
    indexers = iter->second;
  }
  auto m_iter = quant_memory_vector_indexers_.find(field_name);
  if (m_iter != quant_memory_vector_indexers_.end()) {
    indexers.push_back(m_iter->second);
  }

  std::vector<VectorColumnIndexer::Ptr> normal_indexers;
  iter = vector_indexers_.find(field_name);
  if (iter != vector_indexers_.end()) {
    normal_indexers = iter->second;
  }
  m_iter = memory_vector_indexers_.find(field_name);
  if (m_iter != memory_vector_indexers_.end()) {
    normal_indexers.push_back(m_iter->second);
  }

  auto field = collection_schema_->get_field(field_name);
  auto vector_index_params =
      std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());
  MetricType metric_type = vector_index_params->metric_type();
  // Quantizers that need training leave new segments with only raw Flat
  // blocks until optimize builds their quantized index. Search those blocks
  // in the meantime, including writes flushed to disk or reopened later.
  const bool is_quantized = !indexers.empty();
  if (!is_quantized) {
    indexers = normal_indexers;
  }
  auto blocks = get_persist_block_metas(
      is_quantized ? BlockType::VECTOR_INDEX_QUANTIZE : BlockType::VECTOR_INDEX,
      field_name);

  return std::make_shared<CombinedVectorColumnIndexer>(
      indexers, normal_indexers, *field, *segment_meta_, std::move(blocks),
      metric_type, is_quantized);
}

VectorColumnIndexer::Ptr SegmentImpl::get_memory_vector_indexer(
    const std::string &field_name) {
  auto iter = memory_vector_indexers_.find(field_name);
  if (iter != memory_vector_indexers_.end()) {
    return iter->second;
  }
  return nullptr;
}

VectorColumnIndexer::Ptr SegmentImpl::get_memory_quant_vector_indexer(
    const std::string &field_name) {
  auto iter = quant_memory_vector_indexers_.find(field_name);
  if (iter != quant_memory_vector_indexers_.end()) {
    return iter->second;
  }
  return nullptr;
}

std::vector<VectorColumnIndexer::Ptr> SegmentImpl::get_vector_indexer(
    const std::string &field_name) const {
  // Shared: finish_memory_components() appends the flushed memory indexer to
  // this map.
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  auto iter = vector_indexers_.find(field_name);
  if (iter != vector_indexers_.end()) {
    return iter->second;
  }
  return std::vector<VectorColumnIndexer::Ptr>();
}

std::vector<VectorColumnIndexer::Ptr> SegmentImpl::get_quant_vector_indexer(
    const std::string &field_name) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  std::vector<VectorColumnIndexer::Ptr> col_indexers;
  auto iter = quant_vector_indexers_.find(field_name);
  if (iter != quant_vector_indexers_.end()) {
    return iter->second;
  }
  return std::vector<VectorColumnIndexer::Ptr>();
}

InvertedColumnIndexer::Ptr SegmentImpl::get_scalar_indexer(
    const std::string &field_name) const {
  if (invert_indexers_) {
    return (*invert_indexers_)[field_name];
  }
  return nullptr;
}

const IndexFilter::Ptr SegmentImpl::get_filter() {
  return delete_store_->empty() ? nullptr : filter_;
}

Status SegmentImpl::create_all_vector_indexes(
    int concurrency, SegmentMeta::Ptr *segment_meta,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr> *vector_indexers,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        *quant_vector_indexers) {
  const auto &vector_fields = collection_schema_->vector_fields();

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_writing_forward_block();

  std::set<std::string> vector_field_names;
  for (const auto &field : vector_fields) {
    auto s = create_vector_index(field->name(), field->index_params(),
                                 concurrency, &new_segment_meta,
                                 vector_indexers, quant_vector_indexers);
    CHECK_RETURN_STATUS(s);
    vector_field_names.insert(field->name());
  }

  new_segment_meta->set_indexed_vector_fields(vector_field_names);
  *segment_meta = new_segment_meta;

  return Status::OK();
}

Result<VectorColumnIndexer::Ptr> SegmentImpl::merge_vector_indexer(
    const std::string &index_file_path, const FieldSchema &field,
    const std::vector<VectorColumnIndexer::Ptr> &source_indexers,
    int concurrency) {
  VectorColumnIndexer::Ptr vector_indexer =
      std::make_shared<VectorColumnIndexer>(index_file_path, field);
  bool succeeded = false;
  auto cleanup_on_failure = ailego::ScopeGuard::Make([&]() {
    if (succeeded) {
      return;
    }
    try {
      if (vector_indexer) {
        (void)vector_indexer->close();
      }
      if (FileHelper::FileExists(index_file_path)) {
        FileHelper::RemoveFile(index_file_path);
      }
    } catch (...) {
      // Never allow cleanup to throw out of a ScopeGuard destructor.
    }
  });

  vector_column_params::ReadOptions options{options_.enable_mmap_, true};

  auto s = vector_indexer->open(options);
  CHECK_RETURN_STATUS_EXPECTED(s);
  vector_column_params::MergeOptions merge_options;
  if (concurrency == 0) {
    merge_options.pool = GlobalResource::Instance().optimize_thread_pool();
    merge_options.write_concurrency =
        static_cast<uint32_t>(merge_options.pool->count());
  } else {
    merge_options.write_concurrency = concurrency;
  }
  // Keep tombstoned vectors: forward rows are unchanged.
  s = vector_indexer->merge(source_indexers, nullptr, merge_options);
  CHECK_RETURN_STATUS_EXPECTED(s);
  s = vector_indexer->flush();
  CHECK_RETURN_STATUS_EXPECTED(s);

  succeeded = true;
  return vector_indexer;
}

Status SegmentImpl::create_vector_index(
    const std::string &column, const IndexParams::Ptr &index_params,
    int concurrency, SegmentMeta::Ptr *segment_meta,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr> *vector_indexers,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        *quant_vector_indexers) {
  auto field = collection_schema_->get_vector_field(column);
  SegmentMeta::Ptr new_segment_meta;
  if (*segment_meta == nullptr) {
    new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
    new_segment_meta->remove_writing_forward_block();
  } else {
    new_segment_meta = *segment_meta;
  }

  if (segment_meta_->vector_indexed(column) &&
      *field->index_params() == *index_params) {
    // if segment is already indexed and index params are same, skip create
    *segment_meta = new_segment_meta;
    return Status::OK();
  }
  new_segment_meta->add_indexed_vector_field(column);

  auto vector_index_params =
      std::dynamic_pointer_cast<VectorIndexParams>(index_params);

  if (vector_index_params->quantize_type() == QuantizeType::UNDEFINED) {
    auto allocated_block_id = allocate_block_id();
    if (!allocated_block_id) return allocated_block_id.error();
    auto block_id = *allocated_block_id;

    auto field_with_new_index_params = std::make_shared<FieldSchema>(*field);
    field_with_new_index_params->set_index_params(index_params);

    std::string index_file_path = FileHelper::MakeVectorIndexPath(
        path_, column, segment_meta_->id(), block_id);
    if (FileHelper::FileExists(index_file_path)) {
      LOG_WARN(
          "Index file[%s] already exists (possible crash residue); cleaning "
          "and overwriting.",
          index_file_path.c_str());
      FileHelper::RemoveFile(index_file_path);
    }
    // Allocate the output slot before creating the file so handing it to
    // the rollback guard cannot fail after a successful merge.
    auto &output = (*vector_indexers)[column];
    auto vector_indexer =
        merge_vector_indexer(index_file_path, *field_with_new_index_params,
                             vector_indexers_[column], concurrency);
    if (!vector_indexer.has_value()) {
      return vector_indexer.error();
    }

    output = std::move(*vector_indexer);

    new_segment_meta->remove_vector_persisted_block(column);
    BlockMeta block;
    block.set_id(block_id);
    block.set_type(BlockType::VECTOR_INDEX);
    block.set_columns({column});
    block.set_min_doc_id(doc_ids_->front());
    block.set_max_doc_id(doc_ids_->back());
    block.set_doc_count(doc_ids_->size());
    new_segment_meta->add_persisted_block(block);

    *segment_meta = new_segment_meta;

  } else {
    auto original_index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());
    const auto configured_flat_data_type =
        segment_detail::FlatStorageDataTypeForField(
            field->data_type(), vector_index_params->flat_data_type());
    const auto desired_flat_data_type =
        configured_flat_data_type == DataType::UNDEFINED
            ? field->data_type()
            : configured_flat_data_type;

    core::IndexProvider::Pointer raw_vector_provider;

    const auto current_flat_params =
        vector_indexers_[column].size() == 1
            ? std::dynamic_pointer_cast<FlatIndexParams>(
                  vector_indexers_[column][0]->field_schema().index_params())
            : nullptr;
    const auto current_flat_data_type =
        current_flat_params &&
                current_flat_params->storage_data_type() != DataType::UNDEFINED
            ? current_flat_params->storage_data_type()
            : field->data_type();

    if (!(vector_index_params->metric_type() ==
              original_index_params->metric_type() &&
          vector_indexers_[column].size() == 1 &&
          current_flat_data_type == desired_flat_data_type)) {
      auto allocated_block_id = allocate_block_id();
      if (!allocated_block_id) return allocated_block_id.error();
      auto block_id = *allocated_block_id;

      auto field_with_flat = std::make_shared<FieldSchema>(*field);
      field_with_flat->set_index_params(MakeDefaultVectorIndexParams(
          vector_index_params->metric_type(),
          vector_index_params->use_flat_contiguous_memory(),
          configured_flat_data_type));

      std::string index_file_path = FileHelper::MakeVectorIndexPath(
          path_, column, segment_meta_->id(), block_id);
      if (FileHelper::FileExists(index_file_path)) {
        LOG_WARN(
            "Index file[%s] already exists (possible crash residue); cleaning "
            "and overwriting.",
            index_file_path.c_str());
        FileHelper::RemoveFile(index_file_path);
      }
      auto &output = (*vector_indexers)[column];
      auto vector_indexer =
          merge_vector_indexer(index_file_path, *field_with_flat,
                               vector_indexers_[column], concurrency);
      if (!vector_indexer.has_value()) {
        return vector_indexer.error();
      }

      output = std::move(*vector_indexer);

      new_segment_meta->remove_vector_persisted_block(column, false);
      BlockMeta block;
      block.set_id(block_id);
      block.set_type(BlockType::VECTOR_INDEX);
      block.set_columns({column});
      block.set_min_doc_id(meta()->min_doc_id());
      block.set_max_doc_id(meta()->max_doc_id());
      block.set_doc_count(meta()->doc_count());
      new_segment_meta->add_persisted_block(block);
      if (vector_index_params->type() == IndexType::HNSW_RABITQ) {
        raw_vector_provider = output->create_index_provider();
      }
    } else if (vector_index_params->type() == IndexType::HNSW_RABITQ) {
      raw_vector_provider =
          vector_indexers_[column][0]->create_index_provider();
    }

    auto field_with_new_index_params = std::make_shared<FieldSchema>(*field);
    field_with_new_index_params->set_index_params(index_params);

    // For HNSW_RABITQ, PrepareQuantizeField trains a reformer with
    // raw_vector_provider. IVF_RABITQ trains inside its builder. For other
    // quantize types, field_with_new_index_params is reused as-is.
    std::shared_ptr<FieldSchema> field_for_quantize;
    {
      auto s = SegmentHelper::PrepareQuantizeField(*field_with_new_index_params,
                                                   raw_vector_provider,
                                                   &field_for_quantize);
      CHECK_RETURN_STATUS(s);
    }

    auto allocated_quant_block_id = allocate_block_id();
    if (!allocated_quant_block_id) return allocated_quant_block_id.error();
    auto quant_block_id = *allocated_quant_block_id;
    std::string index_file_path = FileHelper::MakeQuantizeVectorIndexPath(
        path_, column, segment_meta_->id(), quant_block_id);
    if (FileHelper::FileExists(index_file_path)) {
      LOG_WARN(
          "Index file[%s] already exists (possible crash residue); cleaning "
          "and overwriting.",
          index_file_path.c_str());
      FileHelper::RemoveFile(index_file_path);
    }
    // Reuse insert-time quantized payloads when the quantizer operates on each
    // record independently. This keeps graph construction independent of the
    // configured raw Flat precision. Quantizers requiring full-dataset
    // training continue to consume the raw Flat sources.
    const auto *quantize_sources = &vector_indexers_[column];
    if (segment_detail::CanReuseInsertTimeQuantizedVectors(
            *vector_index_params)) {
      auto quant_iter = quant_vector_indexers_.find(column);
      if (quant_iter != quant_vector_indexers_.end() &&
          !quant_iter->second.empty() &&
          std::all_of(quant_iter->second.begin(), quant_iter->second.end(),
                      [&](const VectorColumnIndexer::Ptr &source) {
                        auto source_params =
                            std::dynamic_pointer_cast<VectorIndexParams>(
                                source->field_schema().index_params());
                        return source_params &&
                               source_params->metric_type() ==
                                   vector_index_params->metric_type() &&
                               source_params->quantize_type() ==
                                   vector_index_params->quantize_type() &&
                               source_params->quantizer_param() ==
                                   vector_index_params->quantizer_param();
                      })) {
        quantize_sources = &quant_iter->second;
      }
    }

    auto &output = (*quant_vector_indexers)[column];
    auto vector_indexer = merge_vector_indexer(
        index_file_path, *field_for_quantize, *quantize_sources, concurrency);
    if (!vector_indexer.has_value()) {
      return vector_indexer.error();
    }

    output = std::move(*vector_indexer);

    new_segment_meta->remove_vector_persisted_block(column, true);
    BlockMeta block;
    block.set_id(quant_block_id);
    block.set_type(BlockType::VECTOR_INDEX_QUANTIZE);
    block.set_columns({column});
    block.set_min_doc_id(meta()->min_doc_id());
    block.set_max_doc_id(meta()->max_doc_id());
    block.set_doc_count(meta()->doc_count());
    new_segment_meta->add_persisted_block(block);

    *segment_meta = new_segment_meta;
  }

  return Status::OK();
}

Status SegmentImpl::drop_vector_index(
    const std::string &column, SegmentMeta::Ptr *segment_meta,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        *vector_indexers) {
  auto field = collection_schema_->get_vector_field(column);
  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_writing_forward_block();
  new_segment_meta->add_indexed_vector_field(column);

  if (*field->index_params() == DefaultVectorIndexParams) {
    *segment_meta = new_segment_meta;
    return Status::OK();
  }

  auto allocated_block_id = allocate_block_id();
  if (!allocated_block_id) return allocated_block_id.error();
  auto block_id = *allocated_block_id;

  auto field_with_default_index = std::make_shared<FieldSchema>(*field);
  field_with_default_index->set_index_params(DefaultVectorIndexParams);

  std::string index_file_path = FileHelper::MakeVectorIndexPath(
      path_, column, segment_meta_->id(), block_id);

  auto &output = (*vector_indexers)[column];
  auto merged = merge_vector_indexer(index_file_path, *field_with_default_index,
                                     vector_indexers_[column], 1);
  if (!merged) return merged.error();
  output = std::move(*merged);
  new_segment_meta->remove_vector_persisted_block(column);

  BlockMeta block;
  block.set_id(block_id);
  block.set_type(BlockType::VECTOR_INDEX);
  block.set_columns({column});
  block.set_min_doc_id(meta()->min_doc_id());
  block.set_max_doc_id(meta()->max_doc_id());
  block.set_doc_count(meta()->doc_count());
  new_segment_meta->add_persisted_block(block);

  *segment_meta = new_segment_meta;

  return Status::OK();
}

Status SegmentImpl::reload_vector_index(
    const CollectionSchema &schema, const SegmentMeta::Ptr &new_segment_meta,
    const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        &vector_indexers,
    const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        &quant_vector_indexers) {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  collection_schema_ = std::make_shared<CollectionSchema>(schema);
  invalidate_fetch_projection();
  segment_meta_ = new_segment_meta;
  fresh_persist_block_offset();
  // Never aborts the reload: the indexers below must still be installed.
  publish_persisted_read_state();

  auto vector_fields = schema.vector_fields();

  for (auto field : vector_fields) {
    auto vector_index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());

    if (vector_index_params->quantize_type() == QuantizeType::UNDEFINED) {
      auto iter = vector_indexers.find(field->name());
      if (iter != vector_indexers.end()) {
        auto indexers = vector_indexers_[field->name()];
        for (auto indexer : indexers) {
          auto s = indexer->destroy();
          CHECK_RETURN_STATUS(s);
        }
        vector_indexers_[field->name()] = {iter->second};
      }
      auto q_iter = quant_vector_indexers_.find(field->name());
      if (q_iter != quant_vector_indexers_.end()) {
        auto q_indexers = q_iter->second;
        for (auto q_indexer : q_indexers) {
          auto s = q_indexer->destroy();
          CHECK_RETURN_STATUS(s);
        }
        quant_vector_indexers_.erase(q_iter);
      }
    } else {
      auto iter = vector_indexers.find(field->name());
      if (iter != vector_indexers.end()) {
        auto indexers = vector_indexers_[field->name()];
        for (auto indexer : indexers) {
          auto s = indexer->destroy();
          CHECK_RETURN_STATUS(s);
        }
        vector_indexers_[field->name()] = {iter->second};
      }
      auto q_iter = quant_vector_indexers.find(field->name());
      if (q_iter != quant_vector_indexers.end()) {
        auto q_indexers = quant_vector_indexers_[field->name()];
        for (auto q_indexer : q_indexers) {
          auto s = q_indexer->destroy();
          CHECK_RETURN_STATUS(s);
        }
        quant_vector_indexers_[field->name()] = {q_iter->second};
      }
    }
  }

  return Status::OK();
}

bool SegmentImpl::vector_index_ready(
    const std::string &column, const IndexParams::Ptr &index_params) const {
  auto field = collection_schema_->get_vector_field(column);
  return segment_meta_->vector_indexed(column) &&
         *field->index_params() == *index_params;
}

bool SegmentImpl::all_vector_index_ready() const {
  for (const auto &field : collection_schema_->vector_fields()) {
    if (!segment_meta_->vector_indexed(field->name())) {
      return false;
    }
  }
  return true;
}

Status SegmentImpl::create_scalar_index(const std::vector<std::string> &columns,
                                        const IndexParams::Ptr &index_params,
                                        SegmentMeta::Ptr *segment_meta,
                                        InvertedIndexer::Ptr *scalar_indexer,
                                        segment_detail::IndexStage &stage) {
  // validate
  std::vector<FieldSchema> fields;
  std::vector<std::string> field_names;

  for (const auto &column : columns) {
    auto field = collection_schema_->get_field(column);
    if (!field || field->is_vector_field()) {
      return Status::InvalidArgument("Invalid column name");
    }

    if (field->index_params() != nullptr) {
      if (*field->index_params() == *index_params) {
        // if already indexed with same params, just skip it
        continue;
      }
      if (field->index_params()->type() != index_params->type()) {
        return Status::InvalidArgument(
            "create_scalar_index: field[", column, "] already has index type ",
            IndexTypeCodeBook::AsString(field->index_params()->type()));
      }
      // same type but different params — will rebuild below
    }

    auto new_field = std::make_shared<FieldSchema>(*field);
    new_field->set_index_params(index_params);

    fields.push_back(*new_field);
    field_names.push_back(new_field->name());
  }

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  if (fields.empty()) {
    *segment_meta = new_segment_meta;
    *scalar_indexer = invert_indexers_;
    return Status::OK();
  }

  new_segment_meta->remove_scalar_index_block();

  // create scalar indexer
  // clone original indexer
  segment_detail::IndexStage pending;
  auto reserved = reserve_ddl_block(BlockType::SCALAR_INDEX, pending.path);
  if (!reserved) return reserved.error();
  const auto block_id = *reserved;
  const auto &new_invert_index_path = pending.path;

  Status s;
  InvertedIndexer::Ptr new_scalar_indexer{nullptr};
  if (invert_indexers_) {
    s = invert_indexers_->create_snapshot(new_invert_index_path);
    CHECK_RETURN_STATUS(s);

    auto inverted_fields_ptr = collection_schema_->invert_fields();
    std::vector<FieldSchema> inverted_fields;
    std::vector<std::string> inverted_field_names;
    for (auto field : inverted_fields_ptr) {
      inverted_fields.push_back(*field);
      inverted_field_names.push_back(field->name());
    }

    new_scalar_indexer = InvertedIndexer::CreateAndOpen(
        collection_schema_->name(), new_invert_index_path, false,
        inverted_fields, false);
    if (!new_scalar_indexer) {
      LOG_ERROR("Failed to create scalar indexer");
      return Status::InternalError("Failed to create scalar indexer");
    }
    for (const auto &field : fields) {
      if (std::find(inverted_field_names.begin(), inverted_field_names.end(),
                    field.name()) != inverted_field_names.end()) {
        s = new_scalar_indexer->remove_column_indexer(field.name());
        CHECK_RETURN_STATUS(s);
      }
      s = new_scalar_indexer->create_column_indexer(field);
      CHECK_RETURN_STATUS(s);
    }
  } else {
    new_scalar_indexer = InvertedIndexer::CreateAndOpen(
        collection_schema_->name(), new_invert_index_path, true, fields, false);
    if (!new_scalar_indexer) {
      LOG_ERROR("Failed to create scalar indexer");
      return Status::InternalError("Failed to create scalar indexer");
    }
  }

  // insert scalar indexer
  auto reader = scan(columns);
  if (reader == nullptr) {
    return Status::InternalError("Failed to create reader");
  }

  int accu_doc_count = 0;
  while (true) {
    auto batch = reader->Next();
    if (!batch.ok()) {
      return Status::InternalError("reader next failed: ",
                                   batch.status().message());
    }

    auto batch_value = batch.ValueOrDie();

    if (!batch_value) {
      break;
    }

    s = SegmentHelper::ReduceScalarIndex(new_scalar_indexer, batch_value,
                                         accu_doc_count);
    if (!s.ok()) {
      LOG_ERROR("Reduce Scalar Index failed, err: %s", s.message().c_str());
    }
    CHECK_RETURN_STATUS(s);

    accu_doc_count += batch_value->num_rows();
  }

  s = new_scalar_indexer->seal(field_names);
  CHECK_RETURN_STATUS(s);

  BlockMeta block;
  block.set_id(block_id);
  block.set_type(BlockType::SCALAR_INDEX);
  // The checkpoint also contains the fields inherited from the source.
  std::unordered_set<std::string> indexed(field_names.begin(),
                                          field_names.end());
  for (const auto &field : collection_schema_->invert_fields()) {
    if (indexed.insert(field->name()).second)
      field_names.push_back(field->name());
  }
  block.set_columns(field_names);
  new_segment_meta->add_persisted_block(block);

  *segment_meta = new_segment_meta;
  *scalar_indexer = std::move(new_scalar_indexer);
  stage.path.swap(pending.path);

  return Status::OK();
}

Status SegmentImpl::drop_scalar_index(const std::vector<std::string> &columns,
                                      SegmentMeta::Ptr *segment_meta,
                                      InvertedIndexer::Ptr *scalar_indexer,
                                      segment_detail::IndexStage &stage) {
  // validate
  for (const auto &column : columns) {
    auto field = collection_schema_->get_field(column);
    if (!field || field->is_vector_field()) {
      return Status::InvalidArgument(
          "Invalid column name to drop scalar index");
    }
  }

  std::vector<FieldSchema> fields;
  std::vector<FieldSchema> drop_fields;
  std::vector<FieldSchema> invert_fields;
  std::vector<std::string> field_names;
  for (const auto &field : collection_schema_->forward_fields()) {
    if (field->index_type() == IndexType::INVERT) {
      invert_fields.push_back(*field);
      if (std::find(columns.begin(), columns.end(), field->name()) !=
          columns.end()) {
        drop_fields.push_back(*field);
        continue;
      }
      fields.push_back(*field);
      field_names.push_back(field->name());
    }
  }

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_scalar_index_block();

  if (fields.empty()) {
    *segment_meta = new_segment_meta;
    *scalar_indexer = nullptr;
    return Status::OK();
  }

  // clone original indexer
  segment_detail::IndexStage pending;
  auto reserved = reserve_ddl_block(BlockType::SCALAR_INDEX, pending.path);
  if (!reserved) return reserved.error();
  const auto block_id = *reserved;
  const auto &new_invert_index_path = pending.path;
  auto s = invert_indexers_->create_snapshot(new_invert_index_path);
  CHECK_RETURN_STATUS(s);

  // Mutate the snapshot copy to remove the dropped columns.
  auto new_scalar_indexer = InvertedIndexer::CreateAndOpen(
      collection_schema_->name(), new_invert_index_path, false, invert_fields,
      false);
  if (!new_scalar_indexer) {
    LOG_ERROR("Failed to create scalar indexer");
    return Status::InternalError("Failed to create scalar indexer");
  }
  for (const auto &field : drop_fields) {
    s = new_scalar_indexer->remove_column_indexer(field.name());
    CHECK_RETURN_STATUS(s);
  }

  // Retained fields usually came from a sealed segment. Persist the metadata
  // deletes without forcing their existing postings through compaction again.
  std::vector<std::string> unsealed;
  for (const auto &name : field_names) {
    if (!(*new_scalar_indexer)[name]->is_sealed()) {
      unsealed.push_back(name);
    }
  }
  s = unsealed.empty() ? new_scalar_indexer->flush()
                       : new_scalar_indexer->seal(unsealed);
  CHECK_RETURN_STATUS(s);

  BlockMeta block;
  block.set_id(block_id);
  block.set_type(BlockType::SCALAR_INDEX);
  block.set_columns(field_names);

  new_segment_meta->add_persisted_block(block);

  *segment_meta = new_segment_meta;
  *scalar_indexer = std::move(new_scalar_indexer);
  stage.path.swap(pending.path);

  return Status::OK();
}

Status SegmentImpl::reload_scalar_index(
    const CollectionSchema &schema, const SegmentMeta::Ptr &segment_meta,
    const InvertedIndexer::Ptr &scalar_indexer) {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  collection_schema_ = std::make_shared<CollectionSchema>(schema);
  invalidate_fetch_projection();
  segment_meta_ = segment_meta;
  // Block offsets must match the new meta on every return below.
  fresh_persist_block_offset();
  // Never aborts the reload: the indexer below must still be installed.
  publish_persisted_read_state();

  if (invert_indexers_ == scalar_indexer) {
    return Status::OK();
  }

  if (!scalar_indexer) {
    if (invert_indexers_) {
      auto old_dir = invert_indexers_->working_dir();
      invert_indexers_ = nullptr;
      FileHelper::RemoveDirectory(old_dir);
    }
    return Status::OK();
  }


  if (invert_indexers_) {
    auto old_dir = invert_indexers_->working_dir();
    invert_indexers_ = scalar_indexer;
    FileHelper::RemoveDirectory(old_dir);
  } else {
    invert_indexers_ = scalar_indexer;
  }

  return Status::OK();
}

Status SegmentImpl::dump() {
  // Exclusive: flush() below resets memory_store_ and rewrites persist_stores_,
  // the block metadata and the indexer maps. Lock order matches Insert (the
  // caller already holds the collection's exclusive write_mtx_).
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);

  if (sealed_) {
    return Status::NotSupported("Segment has been dumped.");
  }
  auto s = flush_unsafe();
  CHECK_RETURN_STATUS(s);

  if (invert_indexers_ || fts_indexer_) {
    sealing_started_ = true;
  }

  if (invert_indexers_) {
    s = invert_indexers_->seal();
    CHECK_RETURN_STATUS(s);
  }

  s = dump_fts_indexers();
  CHECK_RETURN_STATUS(s);

  sealed_ = true;

  return Status::OK();
}

void SegmentImpl::remove_writing_forward_block() {
  // Exclusive: dump() has already released seg_mtx_ by the time the collection
  // seals the switched-out segment. Queries cannot observe the segment
  // between the two steps below.
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  segment_meta_->remove_writing_forward_block();
  publish_persisted_read_state();
}

Status SegmentImpl::flush() {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  return flush_unsafe();
}

Status SegmentImpl::sync_wal() {
  CHECK_SEGMENT_READONLY_RETURN_STATUS;
  WalFilePtr wal;
  uint64_t target;
  {
    std::shared_lock lock(seg_mtx_);
    wal = wal_file_;
    if (!wal) {
      return Status::OK();
    }
    target = wal->last_sequence();
  }
  if (wal->sync(target) != 0) {
    return Status::InternalError("Failed to sync WAL for segment ", id());
  }
  return Status::OK();
}

Status SegmentImpl::flush_for_close() {
  std::lock_guard lock(seg_mtx_);
  close_flush_attempted_ = true;
  return flush_unsafe(false);
}

Status SegmentImpl::flush_unsafe(bool reopen_for_serving) try {
  CHECK_SEGMENT_READONLY_RETURN_STATUS;

  if (retired_wal_) return remove_retired_wal();
  if (wal_file_ == nullptr || !wal_file_->has_record()) {
    return Status::OK();
  }

  if (wal_file_) {
    if (wal_file_->flush() != 0) {
      LOG_ERROR("WAL flush failed: segment[%d]", id());
      return Status::InternalError("Failed to flush WAL: segment[", id(), "]");
    }
  }

  Status s;

  if (memory_store_) {
    s = memory_store_->flush();
    CHECK_RETURN_STATUS(s);
  }

  // flush scalar indexer
  if (invert_indexers_) {
    s = invert_indexers_->flush();
    CHECK_RETURN_STATUS(s);
  }

  // flush FTS indexers
  if (has_fts_) {
    s = flush_fts_indexers();
    CHECK_RETURN_STATUS(s);
  }

  // flush vector indexer
  for (const auto &indexer : memory_vector_indexers_) {
    if (indexer.second) {
      s = indexer.second->flush();
      CHECK_RETURN_STATUS(s);
    }
  }

  // flush quant vector indexer
  for (const auto &indexer : quant_memory_vector_indexers_) {
    if (indexer.second) {
      s = indexer.second->flush();
      CHECK_RETURN_STATUS(s);
    }
  }

  const auto suffix =
      version_manager_ ? version_manager_->delete_snapshot_path_suffix() : 0;
  WritingSegmentDelta delta(*segment_meta_, suffix);
  const auto &block = *segment_meta_->writing_forward_block();
  const auto next_doc_id = doc_id_allocator_.load();
  // A failed insert may have consumed an ID without opening a memory store.
  const bool rotate = memory_store_ || next_doc_id != block.min_doc_id();
  if (rotate) {
    // Exclusive writer lock keeps the reservation stable through publish.
    const auto next_block = block_id_allocator_->load();
    if (next_block > std::numeric_limits<BlockID>::max())
      return ResourceExhausted();
    delta.next_writing_block.emplace(static_cast<BlockID>(next_block),
                                     BlockType::SCALAR, next_doc_id, 0, 0,
                                     block.columns());
  }
  if (memory_store_) {
    auto &added = delta.appended_blocks;
    added.reserve(1 + memory_vector_indexers_.size() +
                  quant_memory_vector_indexers_.size());
    added.push_back(block);
    auto stage_vectors = [&](const auto &writers, const auto &ids,
                             BlockType type) {
      for (const auto &item : writers) {
        const auto &column = item.first;
        added.emplace_back(ids.at(column), type, block.min_doc_id(),
                           block.max_doc_id(), block.doc_count(),
                           std::vector<std::string>{column});
      }
    };
    stage_vectors(memory_vector_indexers_, memory_vector_block_ids_,
                  BlockType::VECTOR_INDEX);
    stage_vectors(quant_memory_vector_indexers_, quant_memory_vector_block_ids_,
                  BlockType::VECTOR_INDEX_QUANTIZE);
    s = segment_detail::ReserveForAppendN(segment_meta_->persisted_blocks(),
                                          added.size());
    CHECK_RETURN_STATUS(s);
  }

  if (version_manager_ && delete_store_ &&
      delete_store_->modified_since_last_flush()) {
    delta.delete_snapshot_suffix = suffix + 1;
  }
  std::string retired_delete_path;
  auto publish_manifest = [&]() -> Status {
    if (id_map_) {
      auto status = id_map_->flush();
      CHECK_RETURN_STATUS(status);
    }
    if (!version_manager_) return Status::OK();

    std::string pending_path;
    bool published = false;
    auto cleanup = ailego::ScopeGuard::Make([&] {
      if (published || pending_path.empty()) return;
      try {
        (void)FileHelper::RemoveFile(pending_path);
      } catch (...) {
        // Recovery can remove the unreferenced snapshot.
      }
    });
    // Only take ownership of a new file after the manager validated the
    // segment and deletion suffix. A stale request must never unlink it.
    auto snapshot = [&] {
      retired_delete_path =
          FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, suffix);
      pending_path = FileHelper::MakeFilePath(path_, FileID::DELETE_FILE,
                                              *delta.delete_snapshot_suffix);
      return delete_store_->snapshot(pending_path);
    };
    const bool standalone = writer_mode_ == WriterMode::Standalone;
    auto status = version_manager_->flush_writing_segment(
        delta, snapshot, standalone,
        standalone ? segment_meta_.get() : nullptr);
    published = status.ok();
    return status;
  };

  s = memory_store_ ? finish_memory_components(delta, reopen_for_serving,
                                               publish_manifest)
                    : publish_manifest();
  CHECK_RETURN_STATUS(s);
  const bool has_snapshot = delta.delete_snapshot_suffix.has_value();
  std::move(delta).commit(*segment_meta_);
  if (rotate) block_id_allocator_->fetch_add(1);
  if (has_snapshot) delete_store_->mark_flushed();

  retired_wal_ = std::move(wal_file_);
  s = remove_retired_wal();

  if (!retired_delete_path.empty()) {
    try {
      (void)FileHelper::RemoveFile(retired_delete_path);
    } catch (...) {
      // Preserve the WAL removal result once the manifest is authoritative.
    }
  }

  return s;
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status SegmentImpl::remove_retired_wal() {
  if (retired_wal_->remove() != 0) {
    return Status::InternalError("Failed to remove WAL for segment ", id());
  }
  retired_wal_.reset();
  return Status::OK();
}

Status SegmentImpl::destroy() {
  if (need_destroyed_) {
    return Status::InvalidArgument("Segment has been marked need destroyed");
  }
  need_destroyed_ = true;

  // destroy() may be called while the collection holds its exclusive schema
  // lock. Release mapped files and other handles here, but defer recursive
  // directory removal until the final reference is released outside the lock.
  auto s = close();
  CHECK_RETURN_STATUS(s);
  return Status::OK();
}

bool SegmentImpl::validate(const std::vector<std::string> &columns) const {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return false;
  }
  for (const auto &column : columns) {
    if (column == LOCAL_ROW_ID || column == GLOBAL_DOC_ID ||
        column == USER_ID) {
      continue;
    }
    if (collection_schema_->get_forward_field(column) == nullptr) {
      LOG_ERROR("Validate failed. unknown column: %s", column.c_str());
      return false;
    }
  }
  return true;
}

TablePtr SegmentImpl::fetch_perf(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &result_schema,
    const std::vector<int> &segment_doc_ids,
    const std::vector<uint64_t> &chunk_offsets) const {
  std::vector<std::shared_ptr<arrow::ChunkedArray>> chunk_arrays;
  chunk_arrays.resize(columns.size());

  bool has_segment_row_id_column = false;
  size_t segment_row_id_col_index = 0;

  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i] == LOCAL_ROW_ID) {
      has_segment_row_id_column = true;
      segment_row_id_col_index = i;
      chunk_arrays[i] = nullptr;
      continue;
    }
    chunk_arrays[i] = persisted_read_state_->columns.at(columns[i]).data;
  }

  std::vector<std::shared_ptr<arrow::Array>> result_arrays(columns.size());

  // Parallel to segment_doc_ids: each pair is (chunk_index, row_index_in_chunk)
  std::vector<std::pair<int64_t, int64_t>> chunk_row_indices_for_ids;
  for (const auto segment_doc_id : segment_doc_ids) {
    if (segment_doc_id < 0 ||
        static_cast<uint64_t>(segment_doc_id) >= segment_meta_->doc_count()) {
      LOG_ERROR("Segment doc ID %d is out of bounds", segment_doc_id);
      return nullptr;
    }

    auto it = std::upper_bound(chunk_offsets.begin(), chunk_offsets.end(),
                               segment_doc_id);
    if (it == chunk_offsets.begin() || it == chunk_offsets.end()) {
      LOG_ERROR("Segment doc ID %d is out of chunk bounds", segment_doc_id);
      return nullptr;
    }
    int chunk_index =
        static_cast<int>(std::distance(chunk_offsets.begin(), it) - 1);
    int64_t row_index_in_chunk = segment_doc_id - chunk_offsets[chunk_index];
    chunk_row_indices_for_ids.emplace_back(chunk_index, row_index_in_chunk);
  }

  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i] == LOCAL_ROW_ID) {
      continue;
    }
    const auto &source_column = chunk_arrays[i];
    std::shared_ptr<arrow::Array> array;
    auto status = BuildArrayFromIndicesWithType(
        source_column, chunk_row_indices_for_ids, &array);
    if (!status.ok()) {
      LOG_ERROR("BuildArrayFromIndices failed: %s", status.ToString().c_str());
      return nullptr;
    }
    result_arrays[i] = array;
  }

  if (has_segment_row_id_column) {
    std::vector<uint64_t> values;
    values.reserve(segment_doc_ids.size());
    for (const auto segment_doc_id : segment_doc_ids) {
      values.push_back(segment_doc_id);
    }

    arrow::UInt64Builder builder;
    auto s = builder.AppendValues(values);
    if (!s.ok()) {
      LOG_ERROR("Failed to append values to builder: %s", s.message().c_str());
      return nullptr;
    }
    std::shared_ptr<arrow::Array> array;
    s = builder.Finish(&array);
    if (!s.ok()) {
      LOG_ERROR("Failed to finish builder: %s", s.message().c_str());
      return nullptr;
    }
    result_arrays[segment_row_id_col_index] = array;
  }

  return arrow::Table::Make(result_schema, result_arrays,
                            static_cast<int64_t>(segment_doc_ids.size()));
}

const std::vector<uint64_t> *SegmentImpl::get_fetch_perf_chunk_offsets(
    const std::vector<std::string> &columns) const {
  if (!persisted_read_state_ || persisted_read_state_->fetch_offsets.empty()) {
    return nullptr;
  }
  const auto &state = *persisted_read_state_;
  if (state.common_fetch_layout) return &state.fetch_offsets.front();
  size_t common_layout = INVALID_CHUNK_LAYOUT_ID;
  for (const auto &name : columns) {
    if (name == LOCAL_ROW_ID) continue;
    const auto it = state.columns.find(name);
    if (it == state.columns.end() ||
        it->second.fetch_layout == INVALID_CHUNK_LAYOUT_ID) {
      return nullptr;
    }
    if (common_layout != INVALID_CHUNK_LAYOUT_ID &&
        common_layout != it->second.fetch_layout) {
      return nullptr;
    }
    common_layout = it->second.fetch_layout;
  }
  return common_layout == INVALID_CHUNK_LAYOUT_ID
             ? nullptr
             : &state.fetch_offsets[common_layout];
}

TablePtr SegmentImpl::fetch_shared_block(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &result_schema,
    const std::vector<int> &segment_doc_ids) const {
  if (columns.empty() || segment_doc_ids.empty()) return nullptr;
  size_t row_id_column = columns.size();
  for (size_t i = 0; i < columns.size(); ++i) {
    if (std::find(columns.begin(), columns.begin() + i, columns[i]) !=
        columns.begin() + i) {
      return nullptr;
    }
    if (columns[i] == LOCAL_ROW_ID) row_id_column = i;
  }
  const bool has_row_id = row_id_column != columns.size();
  std::vector<std::string> physical_columns;
  if (has_row_id) {
    physical_columns.reserve(columns.size() - 1);
    for (const auto &column : columns) {
      if (column != LOCAL_ROW_ID) physical_columns.push_back(column);
    }
    if (physical_columns.empty()) return nullptr;
  }
  const auto &stored_columns = has_row_id ? physical_columns : columns;

  const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
  const auto &offsets = get_persist_block_offsets(BlockType::SCALAR);
  if (blocks.size() != offsets.size() ||
      blocks.size() != persist_stores_.size()) {
    return nullptr;
  }
  // All selected columns must have the same contiguous block layout. Map
  // each requested row once, rather than rebuilding a row/column map.
  int64_t persisted_rows = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (offsets[i] != persisted_rows) return nullptr;
    for (const auto &column : stored_columns) {
      if (!blocks[i].contain_column(column)) return nullptr;
    }
    persisted_rows += blocks[i].doc_count_;
  }

  BaseForwardStore *store = nullptr;
  int64_t begin = 0;
  int64_t end = 0;
  const int first = segment_doc_ids.front();
  if (first >= 0 && first < persisted_rows) {
    auto it = std::upper_bound(offsets.begin(), offsets.end(), first);
    const size_t index = it - offsets.begin() - 1;
    begin = offsets[index];
    end = begin + blocks[index].doc_count_;
    store = persist_stores_[index].get();
  } else if (segment_meta_->has_writing_forward_block() && memory_store_) {
    const auto &block = segment_meta_->writing_forward_block().value();
    for (const auto &column : stored_columns) {
      if (!block.contain_column(column)) return nullptr;
    }
    begin = persisted_rows;
    end = begin + block.doc_count_;
    store = memory_store_.get();
  }
  if (!store) return nullptr;

  auto finish = [&](arrow::ChunkedArrayVector arrays) -> TablePtr {
    if (has_row_id) {
      // The synthetic ID is segment-local, even for a single persisted block.
      arrow::UInt64Builder builder;
      if (!builder.Reserve(segment_doc_ids.size()).ok()) return nullptr;
      for (int row : segment_doc_ids) builder.UnsafeAppend(row);
      auto ids = builder.Finish();
      if (!ids.ok()) return nullptr;
      arrays[row_id_column] = std::make_shared<arrow::ChunkedArray>(*ids);
    }
    return arrow::Table::Make(result_schema, std::move(arrays),
                              segment_doc_ids.size());
  };
  auto matches = [&](const TablePtr &table, size_t rows) {
    if (!table || table->num_rows() != static_cast<int64_t>(rows) ||
        table->num_columns() != static_cast<int>(stored_columns.size()))
      return false;
    for (size_t i = 0; i < stored_columns.size(); ++i) {
      const size_t output = i + (has_row_id && i >= row_id_column);
      if (table->field(i)->name() != stored_columns[i] ||
          !table->column(i)->type()->Equals(
              result_schema->field(output)->type()))
        return false;
    }
    return true;
  };
  auto finish_gather = [&](const TablePtr &table) -> TablePtr {
    if (!matches(table, segment_doc_ids.size())) return nullptr;
    for (const auto &array : table->columns()) {
      if (array->num_chunks() != 1 || array->length() != table->num_rows())
        return nullptr;
    }
    auto arrays = table->columns();
    if (has_row_id) arrays.insert(arrays.begin() + row_id_column, nullptr);
    return finish(std::move(arrays));
  };

  if (std::all_of(segment_doc_ids.begin(), segment_doc_ids.end(),
                  [&](int row) { return row >= begin && row < end; })) {
    if (begin == 0)
      return finish_gather(store->fetch(stored_columns, segment_doc_ids));
    std::vector<int> rows;
    rows.reserve(segment_doc_ids.size());
    for (int row : segment_doc_ids)
      rows.push_back(static_cast<int>(row - begin));
    return finish_gather(store->fetch(stored_columns, rows));
  }

  // seg_mtx_ keeps stores alive throughout routing and synchronous copies.
  struct BlockRows {
    BaseForwardStore *store = nullptr;
    size_t request_index = 0;
    std::vector<int> rows;
    TablePtr table;
  };
  struct OutputRun {
    BlockRows *group;
    int64_t offset;
    int64_t length;
  };
  // Allocate bookkeeping only for blocks touched by this request.
  std::map<size_t, BlockRows> groups;
  std::vector<OutputRun> runs;
  runs.reserve(segment_doc_ids.size());
  for (int row : segment_doc_ids) {
    if (row < 0) return nullptr;
    size_t index;
    int64_t block_begin;
    if (row < persisted_rows) {
      auto it = std::upper_bound(offsets.begin(), offsets.end(), row);
      index = it - offsets.begin() - 1;
      block_begin = offsets[index];
    } else {
      if (!segment_meta_->has_writing_forward_block() || !memory_store_) {
        return nullptr;
      }
      const auto &block = segment_meta_->writing_forward_block().value();
      if (row >= persisted_rows + block.doc_count_) return nullptr;
      for (const auto &column : stored_columns) {
        if (!block.contain_column(column)) return nullptr;
      }
      index = blocks.size();
      block_begin = persisted_rows;
    }
    auto &group = groups[index];
    if (group.rows.empty()) {
      group.store = index == blocks.size() ? memory_store_.get()
                                           : persist_stores_[index].get();
      if (!group.store) return nullptr;
    }
    const int64_t offset = group.rows.size();
    group.rows.push_back(static_cast<int>(row - block_begin));
    if (!runs.empty() && runs.back().group == &group &&
        runs.back().offset + runs.back().length == offset) {
      ++runs.back().length;
    } else {
      runs.push_back({&group, offset, 1});
    }
  }
  // Only persisted BP blocks need the cross-store gather. Mixed layouts,
  // mmap and memory rows share the grouped fallback below.
  if (!options_.enable_mmap_ && groups.rbegin()->first < blocks.size() &&
      segment_doc_ids.size() <= std::numeric_limits<int>::max()) {
    std::vector<BufferPoolForwardStore::FetchBlock> requests;
    requests.reserve(groups.size());
    for (auto &[index, group] : groups) {
      auto *buffered = dynamic_cast<BufferPoolForwardStore *>(group.store);
      if (!buffered) break;
      group.request_index = requests.size();
      requests.push_back({buffered, {}});
      requests.back().rows.reserve(group.rows.size());
    }
    if (requests.size() == groups.size()) {
      int output = 0;
      for (const auto &run : runs) {
        auto &selected = requests[run.group->request_index].rows;
        for (int64_t row = 0; row < run.length; ++row)
          selected.emplace_back(output++, run.group->rows[run.offset + row]);
      }
      auto table = BufferPoolForwardStore::fetch_blocks(stored_columns,
                                                        requests, output);
      if (table) return finish_gather(table);
    }
  }

  for (auto &entry : groups) {
    auto &group = entry.second;
    group.table = group.store->fetch(stored_columns, group.rows);
    if (!matches(group.table, group.rows.size())) return nullptr;
  }
  std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays(columns.size());
  for (size_t i = 0; i < stored_columns.size(); ++i) {
    arrow::ArrayVector chunks;
    chunks.reserve(runs.size());
    for (const auto &run : runs) {
      // Store gathers own their buffers. Slices keep that ownership and avoid
      // the Array -> Scalar -> Array round trip in the general fallback.
      auto slice = run.group->table->column(i)->Slice(run.offset, run.length);
      chunks.insert(chunks.end(), slice->chunks().begin(),
                    slice->chunks().end());
    }
    const size_t output = i + (has_row_id && i >= row_id_column);
    arrays[output] = std::make_shared<arrow::ChunkedArray>(
        std::move(chunks), result_schema->field(output)->type());
  }
  return finish(std::move(arrays));
}

TablePtr SegmentImpl::fetch_normal(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &result_schema,
    const std::vector<int> &segment_doc_ids) const {
  if (auto table =
          fetch_shared_block(columns, result_schema, segment_doc_ids)) {
    return table;
  }
  // Store scalars per column: column_index -> (output_row, scalar)
  std::vector<std::vector<std::pair<int, std::shared_ptr<arrow::Scalar>>>>
      column_results(columns.size());

  // Collect segment-local row IDs when LOCAL_ROW_ID is requested.
  std::vector<std::pair<int, uint64_t>> segment_row_id_values;

  // Group fetch requests by block:
  //   block_index -> {column -> [(output_row, block_row)]}
  //   block_index >= 0: persisted store
  //   block_index == -1: memory store
  std::map<int, std::map<std::string, std::vector<std::pair<int, int>>>>
      block_request_map;

  const auto &block_offsets = get_persist_block_offsets(BlockType::SCALAR);
  const auto &block_metas = get_persist_block_metas(BlockType::SCALAR);

  // Phase 1: Map each (segment_doc_id, column) to its block and block-local
  // row.
  for (int output_row = 0;
       output_row < static_cast<int>(segment_doc_ids.size()); ++output_row) {
    int segment_doc_id = segment_doc_ids[output_row];

    for (size_t col_index = 0; col_index < columns.size(); ++col_index) {
      const std::string &col = columns[col_index];
      if (col == LOCAL_ROW_ID) {
        segment_row_id_values.emplace_back(output_row, segment_doc_id);
        continue;
      }
      int offset_idx = -1;
      int block_index = find_persist_block_id(BlockType::SCALAR, segment_doc_id,
                                              col, &offset_idx);

      int block_row = -1;
      if (block_index != -1 && offset_idx > -1 &&
          offset_idx < static_cast<int>(block_offsets.size())) {
        block_row = segment_doc_id - block_offsets[offset_idx];
        block_request_map[block_index][col].emplace_back(output_row, block_row);
        continue;
      }

      // Check memory store
      if (segment_meta_->has_writing_forward_block()) {
        int mem_offset =
            block_offsets.empty()
                ? 0
                : block_offsets.back() + block_metas.back().doc_count_;
        const auto &mem_block = segment_meta_->writing_forward_block().value();

        if (mem_offset <= segment_doc_id &&
            segment_doc_id <
                mem_offset + static_cast<int>(mem_block.doc_count_)) {
          block_row = segment_doc_id - mem_offset;
          block_request_map[-1][col].emplace_back(output_row, block_row);
          continue;
        }
      }

      LOG_ERROR("Segment doc ID %d not found in segment %d", segment_doc_id,
                id());
      return nullptr;
    }
  }

  // Phase 2: Execute batched fetch per block
  for (const auto &[block_index, col_to_rows] : block_request_map) {
    std::vector<std::string> fetch_columns;
    std::vector<int> fetch_block_rows;
    std::vector<std::pair<int, int>>
        output_to_result_index;  // (output_row, result_pos)

    fetch_columns.reserve(col_to_rows.size());
    for (const auto &kv : col_to_rows) {
      fetch_columns.push_back(kv.first);
    }

    // all column has same output size, here just take first column
    for (const auto &[output_row, block_row] :
         col_to_rows.at(fetch_columns[0])) {
      fetch_block_rows.push_back(block_row);
      output_to_result_index.emplace_back(
          output_row, static_cast<int>(fetch_block_rows.size() - 1));
    }

    std::shared_ptr<arrow::Table> block_table;
    if (block_index >= 0 &&
        block_index < static_cast<int>(persist_stores_.size())) {
      block_table =
          persist_stores_[block_index]->fetch(fetch_columns, fetch_block_rows);
    } else if (block_index == -1 && memory_store_) {
      block_table = memory_store_->fetch(fetch_columns, fetch_block_rows);
    }

    // Every request here was routed to a physical block. A failed or
    // incomplete read must not be materialized as a column of nulls.
    if (!block_table ||
        block_table->num_rows() !=
            static_cast<int64_t>(fetch_block_rows.size()) ||
        block_table->num_columns() != static_cast<int>(fetch_columns.size())) {
      return nullptr;
    }

    // A complete block already has the requested row order. Reuse its owned
    // arrays instead of converting them to scalars and rebuilding them.
    if (block_request_map.size() == 1 &&
        block_table->num_rows() ==
            static_cast<int64_t>(segment_doc_ids.size()) &&
        block_table->num_columns() == static_cast<int>(fetch_columns.size())) {
      const auto &rows = col_to_rows.begin()->second;
      bool complete = rows.size() == segment_doc_ids.size();
      for (size_t row = 0; complete && row < rows.size(); ++row) {
        complete = rows[row].first == static_cast<int>(row);
      }
      for (const auto &entry : col_to_rows) {
        complete = complete && entry.second == rows;
      }
      const auto local_row_id_count =
          std::count(columns.begin(), columns.end(), LOCAL_ROW_ID);
      complete = complete && local_row_id_count <= 1 &&
                 fetch_columns.size() + local_row_id_count == columns.size();
      std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays(columns.size());
      for (size_t col = 0; complete && col < columns.size(); ++col) {
        if (columns[col] == LOCAL_ROW_ID) continue;
        const auto it = std::lower_bound(fetch_columns.begin(),
                                         fetch_columns.end(), columns[col]);
        complete = it != fetch_columns.end() && *it == columns[col];
        if (!complete) break;
        const auto &array = block_table->column(it - fetch_columns.begin());
        complete = array->num_chunks() == 1 &&
                   array->length() == block_table->num_rows() &&
                   array->type()->Equals(result_schema->field(col)->type());
        arrays[col] = array;
      }
      if (complete) {
        if (local_row_id_count == 1) {
          arrow::UInt64Builder builder;
          auto status = builder.Reserve(segment_doc_ids.size());
          for (int row : segment_doc_ids) {
            if (!status.ok()) break;
            status = builder.Append(static_cast<uint64_t>(row));
          }
          std::shared_ptr<arrow::Array> array;
          if (status.ok()) status = builder.Finish(&array);
          if (!status.ok()) {
            LOG_ERROR("Build row IDs failed: %s", status.ToString().c_str());
            return nullptr;
          }
          const auto pos =
              std::find(columns.begin(), columns.end(), LOCAL_ROW_ID);
          arrays[pos - columns.begin()] =
              std::make_shared<arrow::ChunkedArray>(std::move(array));
        }
        return arrow::Table::Make(result_schema, std::move(arrays),
                                  segment_doc_ids.size());
      }
    }

    // Fill results
    for (size_t i = 0; i < fetch_columns.size(); ++i) {
      const std::string &col = fetch_columns[i];
      auto col_it = std::find(columns.begin(), columns.end(), col);
      if (col_it == columns.end()) continue;
      size_t col_index = std::distance(columns.begin(), col_it);

      auto chunked_array = block_table->column(i)->chunks();
      auto flat_array_res =
          arrow::Concatenate(chunked_array, arrow::default_memory_pool());
      if (!flat_array_res.ok()) {
        LOG_ERROR("Concatenate failed: %s",
                  flat_array_res.status().message().c_str());
        return nullptr;
      }
      auto flat_array = flat_array_res.ValueOrDie();

      for (size_t j = 0; j < fetch_block_rows.size(); ++j) {
        auto scalar_result = flat_array->GetScalar(j);
        if (!scalar_result.ok()) return nullptr;
        int output_row = output_to_result_index[j].first;
        column_results[col_index].emplace_back(
            output_row, std::move(scalar_result.ValueOrDie()));
      }
    }
  }

  // Phase 3: Construct result arrays
  std::vector<std::shared_ptr<arrow::Array>> result_arrays(columns.size());

  bool has_segment_row_id_column = false;
  size_t segment_row_id_col_index = -1;

  for (size_t col_index = 0; col_index < columns.size(); ++col_index) {
    const std::string &col = columns[col_index];
    if (col == LOCAL_ROW_ID) {
      has_segment_row_id_column = true;
      segment_row_id_col_index = col_index;
      continue;
    }

    auto &result_vec = column_results[col_index];
    std::sort(result_vec.begin(), result_vec.end());

    std::vector<std::shared_ptr<arrow::Scalar>> ordered_scalars;
    auto it = result_vec.begin();
    for (int i = 0; i < static_cast<int>(segment_doc_ids.size()); ++i) {
      while (it != result_vec.end() && it->first < i) {
        ++it;
      }
      if (it != result_vec.end() && it->first == i) {
        ordered_scalars.push_back(it->second);
      } else {
        auto field = result_schema->GetFieldByName(col);
        ordered_scalars.push_back(
            arrow::MakeNullScalar(field ? field->type() : arrow::null()));
      }
    }

    auto status = ConvertScalarVectorToArrayByType(ordered_scalars,
                                                   &result_arrays[col_index]);
    if (!status.ok()) {
      LOG_ERROR("Failed to convert scalars to array for column '%s': %s",
                col.c_str(), status.message().c_str());
      return nullptr;
    }
  }

  // Add segment-local values for the LOCAL_ROW_ID column.
  if (has_segment_row_id_column) {
    std::sort(segment_row_id_values.begin(), segment_row_id_values.end());
    std::vector<uint64_t> values;
    values.reserve(segment_row_id_values.size());
    for (const auto &[row, segment_row_id] : segment_row_id_values) {
      values.push_back(segment_row_id);
    }

    arrow::UInt64Builder builder;
    auto s = builder.AppendValues(values);
    if (!s.ok()) {
      LOG_ERROR("Failed to append values to builder: %s", s.message().c_str());
      return nullptr;
    }
    std::shared_ptr<arrow::Array> array;
    s = builder.Finish(&array);
    if (!s.ok()) {
      LOG_ERROR("Failed to finish builder: %s", s.message().c_str());
      return nullptr;
    }
    result_arrays[segment_row_id_col_index] = std::move(array);
  }

  // Wrap arrays into ChunkedArray and build final table
  std::vector<std::shared_ptr<arrow::ChunkedArray>> result_columns;
  result_columns.reserve(result_arrays.size());
  for (const auto &arr : result_arrays) {
    result_columns.push_back(std::make_shared<arrow::ChunkedArray>(arr));
  }

  return arrow::Table::Make(result_schema, result_columns,
                            static_cast<int64_t>(segment_doc_ids.size()));
}

TablePtr SegmentImpl::fetch(const std::vector<std::string> &columns,
                            const std::vector<int> &segment_doc_ids) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  return fetch_unsafe(columns, segment_doc_ids);
}

arrow::Result<arrow::FieldVector> SegmentImpl::forward_fields_unsafe(
    const std::vector<std::string> &columns) const {
  arrow::FieldVector fields;
  fields.reserve(columns.size());
  for (const auto &col : columns) {
    if (col == LOCAL_ROW_ID || col == GLOBAL_DOC_ID) {
      fields.push_back(arrow::field(col, arrow::uint64()));
    } else if (col == USER_ID) {
      fields.push_back(arrow::field(col, arrow::utf8()));
    } else {
      const auto *field = collection_schema_->get_field(col);
      if (!field)
        return arrow::Status::Invalid("Unknown forward column: ", col);
      std::shared_ptr<arrow::Field> converted;
      ARROW_RETURN_NOT_OK(ConvertFieldSchemaToArrowField(field, &converted));
      fields.push_back(std::move(converted));
    }
  }
  return fields;
}

TablePtr SegmentImpl::fetch_unsafe(
    const std::vector<std::string> &columns,
    const std::vector<int> &segment_doc_ids) const {
  if (!validate(columns)) {
    return nullptr;
  }

  auto converted = forward_fields_unsafe(columns);
  if (!converted.ok()) {
    LOG_ERROR("Convert field schema failed: %s",
              converted.status().ToString().c_str());
    return nullptr;
  }
  const auto fields = converted.MoveValueUnsafe();
  auto result_schema = std::make_shared<arrow::Schema>(fields);

  // Early return for empty segment doc IDs.
  if (segment_doc_ids.empty()) {
    arrow::ArrayVector empty_arrays;
    for (const auto &field : fields) {
      empty_arrays.push_back(arrow::MakeEmptyArray(field->type()).ValueOrDie());
    }
    return arrow::Table::Make(result_schema, empty_arrays, 0);
  }

  if (segment_meta_->doc_count() == 0) {
    LOG_ERROR("Segment has no rows");
    return nullptr;
  }

  const auto *chunk_offsets = get_fetch_perf_chunk_offsets(columns);
  if (chunk_offsets != nullptr) {
    return fetch_perf(columns, result_schema, segment_doc_ids, *chunk_offsets);
  }
  return fetch_normal(columns, result_schema, segment_doc_ids);
}

namespace {

// Deletion check for a sealed IPC segment. It maps a segment-local row to its
// global doc ID through the immutable, owned GLOBAL_DOC_ID column, so a
// candidate takes neither the segment lock nor a segment reference. The
// delete bitmap is still consulted live, so deletes made during the query
// remain visible exactly as with the segment's own filter.
class SealedDeletionFilter final : public IndexFilter {
 public:
  SealedDeletionFilter(ForwardColumn::Ptr doc_ids,
                       std::shared_ptr<const DeleteStore> delete_store)
      : doc_ids_(std::move(doc_ids)), delete_store_(std::move(delete_store)) {}

  // Requires a fixed-width uint64 column with one raw span per chunk.
  static bool Supports(const ForwardColumn &doc_ids) {
    return doc_ids.supports_typed_cpu_reads() &&
           doc_ids.layout() == ForwardColumn::Layout::kFixedWidth &&
           doc_ids.type()->id() == arrow::Type::UINT64 &&
           doc_ids.spans().size() == doc_ids.arrays().size();
  }

  bool is_filtered(uint64_t id) const override {
    const auto location = doc_ids_->locate(id);
    // An unknown row is not filtered, as with the segment's own filter.
    if (!location) return false;
    const auto &span = doc_ids_->spans()[location->chunk_index];
    const auto doc_id = reinterpret_cast<const uint64_t *>(
        span.values)[span.offset + location->offset];
    return delete_store_->is_deleted(doc_id);
  }

 private:
  const ForwardColumn::Ptr doc_ids_;
  const std::shared_ptr<const DeleteStore> delete_store_;
};

}  // namespace

arrow::Result<Segment::ForwardReadState> SegmentImpl::prepare_forward_read(
    const std::vector<std::string> &columns, bool with_deletion) try {
  PersistedReadStatePtr state;
  {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    state = persisted_read_state_;
    if (!state || !state->owning_views) {
      // Locked fetch: writing segments, Parquet, and sealed IPC segments
      // whose read state could not be prepared.
      const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
      const auto rows = doc_ids_->size();
      if (closed_ || blocks.size() != persist_stores_.size() ||
          (rows && blocks.empty() && !memory_store_)) {
        return arrow::Status::Invalid(
            "Forward stores are closed or incomplete");
      }
      // Same schema as the locked fetch that will serve the candidates.
      ARROW_ASSIGN_OR_RAISE(auto fields, forward_fields_unsafe(columns));
      return ForwardReadState{arrow::schema(std::move(fields)), rows, nullptr,
                              nullptr};
    }
  }

  // Once captured, projecting columns is independent of DDL and retirement.
  LOG_DEBUG("Forward read captured: rows[%zu] columns[%zu]",
            static_cast<size_t>(state->num_rows), columns.size());
  arrow::FieldVector fields;
  std::vector<ForwardColumn::Ptr> selected;
  fields.reserve(columns.size());
  selected.reserve(columns.size());
  for (const auto &name : columns) {
    const auto it = state->columns.find(name);
    if (it == state->columns.end()) {
      return arrow::Status::Invalid("Unknown forward column: ", name);
    }
    ARROW_ASSIGN_OR_RAISE(auto column, it->second.forward);
    fields.push_back(column->field());
    selected.push_back(std::move(column));
  }
  IndexFilter::Ptr deletion_filter;
  if (with_deletion) {
    ARROW_ASSIGN_OR_RAISE(deletion_filter, state->deletion_filter);
  }
  auto view = ForwardReadView::Compose(arrow::schema(std::move(fields)),
                                       state->num_rows, std::move(selected));
  if (!view) return arrow::Status::Invalid("Invalid forward read view");
  return ForwardReadState{view->schema(),
                          static_cast<uint64_t>(state->num_rows),
                          std::move(view), std::move(deletion_filter)};
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Capture forward read view");
} catch (const std::exception &error) {
  return arrow::Status::IOError("Capture forward read view: ", error.what());
}

ExecBatchPtr SegmentImpl::fetch(const std::vector<std::string> &columns,
                                int segment_doc_id) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  return fetch_exec_unsafe(columns, segment_doc_id);
}

ExecBatchPtr SegmentImpl::fetch_exec_unsafe(
    const std::vector<std::string> &columns, int segment_doc_id) const {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return nullptr;
  }

  const auto &block_offsets = get_persist_block_offsets(BlockType::SCALAR);
  const auto &block_metas = get_persist_block_metas(BlockType::SCALAR);

  bool is_in_single_persist_store = false;
  for (auto &block : block_metas) {
    std::vector<bool> is_column_in_block;
    is_column_in_block.reserve(columns.size());
    for (const auto &column : columns) {
      is_column_in_block.push_back(block.contain_column(column));
    }

    // Count how many columns are in this block
    int count =
        std::count(is_column_in_block.begin(), is_column_in_block.end(), true);

    if (count == 0) {
      // None of the query columns are in this block; continue to the next block
      continue;
    } else if (count == static_cast<int>(columns.size())) {
      // All query columns are present in this block; stop searching
      is_in_single_persist_store = true;
      break;
    } else {
      // Some but not all query columns are in this block (spanning multiple
      // blocks); stop searching
      break;
    }
  }

  if (is_in_single_persist_store) {
    int offset_idx = -1;
    int block_index = find_persist_block_id(BlockType::SCALAR, segment_doc_id,
                                            columns[0], &offset_idx);
    if (block_index != -1 && offset_idx > -1 &&
        offset_idx < static_cast<int>(block_offsets.size())) {
      int block_row = segment_doc_id - block_offsets[offset_idx];
      return persist_stores_[block_index]->fetch(columns, block_row);
    }

    // Check memory store
    if (segment_meta_->has_writing_forward_block()) {
      int mem_offset =
          block_offsets.empty()
              ? 0
              : block_offsets.back() + block_metas.back().doc_count_;
      const auto &mem_block = segment_meta_->writing_forward_block().value();

      if (mem_offset <= segment_doc_id &&
          segment_doc_id <
              mem_offset + static_cast<int>(mem_block.doc_count_)) {
        int block_row = segment_doc_id - mem_offset;
        return memory_store_->fetch(columns, block_row);
      }
    }
  } else {
    auto table = fetch_unsafe(columns, std::vector<int>{segment_doc_id});
    if (table) {
      std::vector<arrow::Datum> datums;
      for (const auto &col : table->columns()) {
        datums.emplace_back(col->chunk(0)->GetScalar(0).ValueOrDie());
      }

      arrow::Result<arrow::compute::ExecBatch> exec_batch_result =
          arrow::compute::ExecBatch::Make(datums, table->num_rows());

      if (exec_batch_result.ok()) {
        arrow::compute::ExecBatch exec_batch = exec_batch_result.ValueOrDie();
        return std::make_shared<arrow::compute::ExecBatch>(exec_batch);
      }
    }
  }

  LOG_ERROR("Segment doc ID %d not found in persist segment", segment_doc_id);
  return nullptr;
}

RecordBatchReaderPtr SegmentImpl::scan(
    const std::vector<std::string> &columns) const {
  if (!validate(columns)) {
    return nullptr;
  }

  std::shared_lock<std::shared_mutex> lock(seg_mtx_);

  const std::vector<BlockMeta> &scalar_blocks =
      get_persist_block_metas(BlockType::SCALAR);

  std::map<std::pair<int64_t, int64_t>,
           std::vector<std::shared_ptr<arrow::ipc::RecordBatchReader>>>
      block_groups;
  bool emit_segment_row_id =
      std::find(columns.begin(), columns.end(), LOCAL_ROW_ID) != columns.end();

  for (size_t i = 0; i < scalar_blocks.size() && i < persist_stores_.size();
       ++i) {
    const auto &block = scalar_blocks[i];
    const auto &store = persist_stores_[i];

    std::vector<std::string> interested_cols;
    for (const auto &col : columns) {
      if (block.contain_column(col)) {
        interested_cols.push_back(col);
      }
    }
    if (interested_cols.empty() && emit_segment_row_id) {
      interested_cols.push_back(GLOBAL_DOC_ID);
    }

    if (interested_cols.empty()) {
      continue;
    }

    auto reader = store->scan(interested_cols);
    if (!reader) {
      continue;
    }

    auto key = std::make_pair(block.min_doc_id(), block.max_doc_id());
    block_groups[key].push_back(std::move(reader));
  }

  if (memory_store_ && memory_store_->num_rows() > 0) {
    std::vector<std::string> memory_scan_columns;
    for (const auto &col : columns) {
      if (col != LOCAL_ROW_ID) {
        memory_scan_columns.push_back(col);
      }
    }
    if (memory_scan_columns.empty()) {
      memory_scan_columns.push_back(GLOBAL_DOC_ID);
    }
    auto reader = memory_store_->scan(memory_scan_columns);
    if (reader) {
      auto &mem_block = segment_meta_->writing_forward_block().value();
      auto key = std::make_pair(mem_block.min_doc_id(), mem_block.max_doc_id());
      block_groups[key].push_back(std::move(reader));
    }
  }

  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (const auto &col : columns) {
    if (col == LOCAL_ROW_ID) {
      continue;
    } else if (col == GLOBAL_DOC_ID) {
      fields.push_back(arrow::field(GLOBAL_DOC_ID, arrow::uint64(), false));
    } else if (col == USER_ID) {
      fields.push_back(arrow::field(USER_ID, arrow::utf8(), false));
    } else {
      auto *field = collection_schema_->get_field(col);
      std::shared_ptr<arrow::Field> arrow_field;
      auto s = ConvertFieldSchemaToArrowField(field, &arrow_field);
      if (!s.ok()) {
        LOG_ERROR("convert field schema: %s to arrow field failed",
                  field->to_string().c_str());
        return nullptr;
      }
      fields.push_back(arrow_field);
    }
  }
  auto target_schema = std::make_shared<arrow::Schema>(fields);

  std::vector<std::shared_ptr<arrow::ipc::RecordBatchReader>> merged_readers;
  for (auto &kv : block_groups) {
    auto &&readers = std::move(kv.second);
    auto merging_reader =
        ColumnMergingReader::Make(target_schema, std::move(readers));
    if (merging_reader) {
      merged_readers.push_back(std::move(merging_reader));
    }
  }

  return std::make_shared<CombinedRecordBatchReader>(std::move(merged_readers),
                                                     columns);
}


////////////////////////////////////////////////////////////////////////////////////
// CombinedRecordBatchReader implementation
////////////////////////////////////////////////////////////////////////////////////

SegmentImpl::CombinedRecordBatchReader::CombinedRecordBatchReader(
    std::vector<std::shared_ptr<arrow::RecordBatchReader>> readers,
    const std::vector<std::string> &columns)
    : readers_(std::move(readers)),
      current_reader_index_(0),
      next_segment_row_id_to_emit_(0) {
  if (!readers_.empty()) {
    auto schema = readers_[0]->schema();
    std::vector<std::shared_ptr<arrow::Field>> selected_fields;
    for (size_t i = 0; i < columns.size(); ++i) {
      auto &col_name = columns[i];
      if (col_name == LOCAL_ROW_ID) {
        selected_fields.push_back(
            arrow::field(LOCAL_ROW_ID, arrow::uint64(), false));
        emit_segment_row_id_ = true;
        segment_row_id_output_col_index_ = static_cast<int>(i);
      } else {
        if (auto field = schema->GetFieldByName(col_name); field) {
          selected_fields.push_back(field);
        }
      }
    }

    projected_schema_ = arrow::schema(selected_fields);
  }
}

SegmentImpl::CombinedRecordBatchReader::~CombinedRecordBatchReader() = default;

std::shared_ptr<arrow::Schema> SegmentImpl::CombinedRecordBatchReader::schema()
    const {
  return projected_schema_;
}

arrow::Status SegmentImpl::CombinedRecordBatchReader::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  *batch = nullptr;
  while (current_reader_index_ < readers_.size()) {
    auto status = readers_[current_reader_index_]->ReadNext(batch);
    if (!status.ok()) {
      return status;
    }

    if (emit_segment_row_id_ && *batch) {
      auto num_rows = (*batch)->num_rows();
      constexpr int64_t kRowIdBytes = sizeof(uint64_t);
      if (num_rows > std::numeric_limits<int64_t>::max() / kRowIdBytes)
        return arrow::Status::CapacityError("Row ID array is too large");
      ARROW_ASSIGN_OR_RAISE(auto values,
                            arrow::AllocateBuffer(num_rows * kRowIdBytes));
      auto *ids = reinterpret_cast<uint64_t *>(values->mutable_data());
      if (num_rows)
        std::iota(ids, ids + num_rows, next_segment_row_id_to_emit_);
      auto segment_row_id_array =
          std::make_shared<arrow::UInt64Array>(num_rows, std::move(values));

      auto result =
          (*batch)->AddColumn(segment_row_id_output_col_index_,
                              projected_schema_->GetFieldByName(LOCAL_ROW_ID),
                              std::move(segment_row_id_array));
      if (!result.ok()) {
        return result.status();
      }
      *batch = std::move(result.ValueOrDie());
      next_segment_row_id_to_emit_ += num_rows;
    }

    if (*batch) {
      return arrow::Status::OK();
    }

    current_reader_index_++;
  }

  *batch = nullptr;
  return arrow::Status::OK();
}

bool SegmentImpl::ready_for_dump_block() {
  return memory_store_ && memory_store_->is_full();
}

template <typename ArrayType, typename ValueType>
Status ProcessChunkData(InvertedColumnIndexer::Ptr *column_indexer,
                        const std::shared_ptr<arrow::Array> &chunk,
                        int64_t &doc_count) {
  auto typed_array = std::dynamic_pointer_cast<ArrayType>(chunk);
  if (typed_array) {
    for (int64_t i = 0; i < typed_array->length(); ++i, ++doc_count) {
      if (typed_array->IsNull(i)) {
        auto status = (*column_indexer)->insert_null(doc_count);
        if (!status.ok()) {
          LOG_ERROR("Failed to insert null value to indexer for doc %zu: %s",
                    (size_t)doc_count, status.message().c_str());
          return status;
        }
      } else {
        ValueType value = typed_array->Value(i);
        std::string value_str(reinterpret_cast<const char *>(&value),
                              sizeof(ValueType));
        auto status = (*column_indexer)->insert(doc_count, value_str);
        if (!status.ok()) {
          LOG_ERROR("Failed to insert numeric value to indexer for doc %zu: %s",
                    (size_t)doc_count, status.message().c_str());
          return status;
        }
      }
    }
  }
  return Status::OK();
}

Status SegmentImpl::insert_array_to_invert_indexer(
    const FieldSchema::Ptr &column_schema,
    const std::shared_ptr<arrow::ChunkedArray> &new_column,
    InvertedColumnIndexer::Ptr *column_indexer) {
  // Iterate through the new column data and insert into the indexer
  int64_t doc_count = 0;
  for (int chunk_index = 0; chunk_index < new_column->num_chunks();
       ++chunk_index) {
    auto chunk = new_column->chunk(chunk_index);

    // Handle different data types based on the column schema
    switch (column_schema->data_type()) {
      case DataType::INT32: {
        auto status = ProcessChunkData<arrow::Int32Array, int32_t>(
            column_indexer, chunk, doc_count);
        CHECK_RETURN_STATUS(status);
        break;
      }
      case DataType::INT64: {
        auto status = ProcessChunkData<arrow::Int64Array, int64_t>(
            column_indexer, chunk, doc_count);
        CHECK_RETURN_STATUS(status);
        break;
      }
      case DataType::UINT32: {
        auto status = ProcessChunkData<arrow::UInt32Array, uint32_t>(
            column_indexer, chunk, doc_count);
        CHECK_RETURN_STATUS(status);
        break;
      }
      case DataType::UINT64: {
        auto status = ProcessChunkData<arrow::UInt64Array, uint64_t>(
            column_indexer, chunk, doc_count);
        CHECK_RETURN_STATUS(status);
        break;
      }
      case DataType::FLOAT: {
        auto status = ProcessChunkData<arrow::FloatArray, float>(
            column_indexer, chunk, doc_count);
        CHECK_RETURN_STATUS(status);
        break;
      }
      case DataType::DOUBLE: {
        auto status = ProcessChunkData<arrow::DoubleArray, double>(
            column_indexer, chunk, doc_count);
        CHECK_RETURN_STATUS(status);
        break;
      }
      default:
        LOG_WARN(
            "Unsupported data type for indexing: %s",
            DataTypeCodeBook::AsString(column_schema->data_type()).c_str());
        break;
    }
  }

  return Status::OK();
}


// The source lock protects the snapshot. All shared handles outlive both
// generations, and only the published generation may retire their files.
SegmentImpl::Ptr SegmentImpl::clone_sealed(const CollectionSchema &schema,
                                           const SegmentMeta &meta) const {
  auto staged = std::make_shared<SegmentImpl>(
      path_, schema, meta, id_map_, delete_store_, version_manager_, doc_ids_);
  staged->options_ = options_;
  staged->options_.read_only_ = true;
  staged->sealed_ = true;
  staged->filter_ = std::make_shared<SegmentIndexFilter>(delete_store_, staged);
  staged->persist_stores_ = persist_stores_;
  staged->invert_indexers_ = invert_indexers_;
  staged->fts_indexer_ = fts_indexer_;
  staged->has_fts_ = has_fts_;
  staged->vector_indexers_ = vector_indexers_;
  staged->quant_vector_indexers_ = quant_vector_indexers_;
  // Only read-only collection queries use this flag. Open verifies it
  // after loading all IDs, so switching a writer need not scan them here.
  staged->has_identity_doc_ids_ = has_identity_doc_ids_;
  staged->block_id_allocator_ = block_id_allocator_;
  return staged;
}

SegmentImpl::Ptr SegmentImpl::prepare_sealed(const SegmentMeta &meta) const {
  std::shared_lock lock(seg_mtx_);
  auto staged = clone_sealed(*collection_schema_, meta);
  segment_detail::CopyPersistBlockContainers(staged->persist_block_offsets_,
                                             persist_block_offsets_);
  segment_detail::CopyPersistBlockContainers(staged->persist_block_metas_,
                                             persist_block_metas_);
  staged->publish_persisted_read_state();
  return staged;
}

SegmentImpl::Ptr SegmentImpl::prepare_vector_reload(
    const VectorIndexTask &task, const CollectionSchema &schema,
    std::vector<VectorColumnIndexer::Ptr> &retired) const {
  std::shared_lock lock(seg_mtx_);
  auto staged = clone_sealed(schema, *task.output_segment_meta_);
  // A quantized rebuild can reuse the original flat index. Only retire
  // handles that are actually replaced in this generation.
  auto replace = [&](auto &next, const auto &built) {
    for (const auto &[name, index] : built) {
      auto &previous = next[name];
      for (const auto &old : previous) {
        if (old != index) retired.push_back(old);
      }
      previous = {index};
    }
  };
  replace(staged->vector_indexers_, task.output_vector_indexers_);
  replace(staged->quant_vector_indexers_, task.output_quant_vector_indexers_);
  // A raw-only replacement also supersedes any old quantized index for
  // that column. Other columns and reused Flat readers stay live.
  for (const auto &[name, _] : task.output_vector_indexers_) {
    if (task.output_quant_vector_indexers_.count(name)) continue;
    auto old = staged->quant_vector_indexers_.find(name);
    if (old == staged->quant_vector_indexers_.end()) continue;
    retired.insert(retired.end(), old->second.begin(), old->second.end());
    staged->quant_vector_indexers_.erase(old);
  }
  staged->fresh_persist_block_offset();
  staged->publish_persisted_read_state();
  return staged;
}

Result<Segment::Ptr> SegmentImpl::stage_column_change(
    const CollectionSchema &target) const try {
  std::shared_lock lock(seg_mtx_);
  if (closed_ || segment_meta_->has_writing_forward_block()) {
    return tl::make_unexpected(Status::FailedPrecondition(
        "Column changes require an open sealed segment"));
  }
  auto staged = clone_sealed(*collection_schema_, *segment_meta_);
  segment_detail::CopyPersistBlockContainers(staged->persist_block_offsets_,
                                             persist_block_offsets_);
  segment_detail::CopyPersistBlockContainers(staged->persist_block_metas_,
                                             persist_block_metas_);
  staged->persisted_read_state_ = persisted_read_state_;
  staged->column_change_ = std::make_unique<ColumnChange>();
  staged->column_change_->original = segment_meta_;
  for (const auto &field : target.invert_fields()) {
    staged->column_change_->target_invert_columns.push_back(field->name());
  }
  return staged;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

Result<BlockID> SegmentImpl::allocate_unused_block_id(BlockType type) {
  for (;;) {
    auto id = allocate_block_id();
    if (!id) return id;
    const auto path = column_artifact_path(type, *id);
    bool occupied = false;
    for (const auto &candidate :
         {path, path + ".tmp", FileHelper::MakeColumnStageMarkerPath(path)}) {
      const auto state = segment_detail::CheckPath(candidate);
      if (state == segment_detail::Presence::Error) {
        return tl::make_unexpected(
            Status::InternalError("Cannot check block path ", candidate));
      }
      if (state == segment_detail::Presence::Exists) occupied = true;
    }
    if (!occupied) return id;
  }
}

Result<BlockID> SegmentImpl::reserve_ddl_block(BlockType type,
                                               std::string &path) {
  for (;;) {
    auto id = allocate_unused_block_id(type);
    if (!id) return id;
    auto artifact = column_artifact_path(type, *id);
    auto created = segment_detail::CreateColumnStageMarker(
        FileHelper::MakeColumnStageMarkerPath(artifact));
    if (!created) return tl::make_unexpected(std::move(created.error()));
    if (!*created) continue;
    // No allocations after exclusive creation until the caller owns cleanup.
    path.swap(artifact);
    return id;
  }
}

Result<BlockID> SegmentImpl::allocate_column_block(BlockType type) {
  if (!column_change_) return allocate_unused_block_id(type);
  auto reserved = column_change_->reserve_created();
  if (!reserved.ok()) return tl::make_unexpected(std::move(reserved));
  std::string path;
  auto block = reserve_ddl_block(type, path);
  if (block) column_change_->created.emplace_back(type, *block);
  return block;
}

std::string SegmentImpl::column_artifact_path(BlockType type,
                                              BlockID block) const {
  if (type == BlockType::SCALAR) {
    return FileHelper::MakeForwardBlockPath(path_, id(), block,
                                            !options_.enable_mmap_);
  }
  if (type == BlockType::FTS_INDEX) {
    return FileHelper::MakeFtsIndexPath(seg_path_, block);
  }
  return FileHelper::MakeInvertIndexPath(path_, id(), block);
}

void SegmentImpl::remove_column_stage_marker(BlockType type,
                                             BlockID block) const noexcept try {
  (void)segment_detail::CleanupColumnArtifact(
      column_artifact_path(type, block), type == BlockType::SCALAR_INDEX, true);
} catch (...) {
  LOG_WARN("Could not remove column stage marker %u in segment %u", block,
           id());
}

void SegmentImpl::remove_column_artifact(BlockType type,
                                         BlockID block) const noexcept try {
  if (!segment_detail::CleanupColumnArtifact(column_artifact_path(type, block),
                                             type == BlockType::SCALAR_INDEX,
                                             false)) {
    LOG_WARN("Deferred cleanup of column block %u in segment %u", block, id());
  }
} catch (...) {
  LOG_WARN("Could not remove column block %u in segment %u", block, id());
}

Status SegmentImpl::prepare_column_commit() try {
  if (!column_change_) return Status::OK();
  prepare_column_reads();
  auto &change = *column_change_;
  auto mark = [this](BlockType type, BlockID id) {
    const auto marker =
        FileHelper::MakeColumnStageMarkerPath(column_artifact_path(type, id));
    auto created = segment_detail::CreateColumnStageMarker(marker);
    if (!created) return std::move(created.error());
    return Status::OK();
  };
  return change.prepare(change.original->persisted_blocks(),
                        segment_meta_->persisted_blocks(), mark);
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

void SegmentImpl::commit_column_change() noexcept {
  auto change = std::move(column_change_);
  if (!change) return;
  for (const auto &[type, block] : change->retired) {
    remove_column_artifact(type, block);
  }
  for (const auto &[type, block] : change->committed_created) {
    remove_column_stage_marker(type, block);
  }
  for (const auto &[type, block] : change->uncommitted_created) {
    remove_column_artifact(type, block);
  }
}

Status SegmentImpl::remove_invert_column(const std::string &column) {
  // The source keeps its checkpoint until the new manifest is published.
  if (column_change_ && column_change_->target_invert_columns.empty()) {
    return Status::OK();
  }
  auto s = reopen_invert_indexer();
  CHECK_RETURN_STATUS(s);
  s = invert_indexers_->remove_column_indexer(column);
  CHECK_RETURN_STATUS(s);
  return invert_indexers_->flush();
}

Status SegmentImpl::sync_invert_columns() {
  // Older manifests can list only the most recently indexed columns, or none.
  std::vector<std::string> local;
  if (!column_change_) {
    for (const auto &field : collection_schema_->invert_fields()) {
      local.push_back(field->name());
    }
  }
  const auto &columns =
      column_change_ ? column_change_->target_invert_columns : local;
  if (columns.empty()) {
    if (invert_indexers_) {
      segment_meta_->remove_scalar_index_block();
      invert_indexers_.reset();
    }
    return Status::OK();
  }
  for (auto &block : segment_meta_->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR_INDEX && invert_indexers_) {
      block.set_columns(columns);
      return Status::OK();
    }
  }
  return Status::InternalError("Missing inverted index in segment ", id());
}

Status SegmentImpl::reopen_invert_indexer(bool read_only) {
  // build invert index path
  uint32_t block_id = 0;
  auto &persist_blocks = segment_meta_->persisted_blocks();
  BlockMeta *index_block = nullptr;
  for (auto &block : persist_blocks) {
    if (block.type() == BlockType::SCALAR_INDEX) {
      block_id = block.id();
      index_block = &block;
      break;
    }
  }
  if (column_change_) {
    if (!index_block || !invert_indexers_) {
      return Status::InternalError("Missing source inverted index");
    }
    auto allocated = allocate_column_block(BlockType::SCALAR_INDEX);
    if (!allocated) return allocated.error();
    block_id = *allocated;
    auto snapshot = invert_indexers_->create_snapshot(
        column_artifact_path(BlockType::SCALAR_INDEX, block_id));
    CHECK_RETURN_STATUS(snapshot);
    index_block->set_id(block_id);
  }
  std::string invert_index_path =
      FileHelper::MakeInvertIndexPath(path_, id(), block_id);

  // build invert index fields
  std::vector<std::string> inverted_field_names;
  auto inverted_fields_ptr = collection_schema_->invert_fields();
  std::vector<FieldSchema> inverted_fields;
  for (auto field : inverted_fields_ptr) {
    inverted_fields.push_back(*field);
    inverted_field_names.push_back(field->name());
  }

  // reopen invert indexer with read_only false
  invert_indexers_.reset();
  invert_indexers_ = InvertedIndexer::CreateAndOpen(collection_schema_->name(),
                                                    invert_index_path, false,
                                                    inverted_fields, read_only);
  if (!invert_indexers_) {
    LOG_ERROR("Failed to create scalar indexer");
    return Status::InternalError("Failed to create scalar indexer");
  }
  return Status::OK();
}

void SegmentImpl::prepare_column_reads() {
  fresh_persist_block_offset();
  publish_persisted_read_state();
}

template <typename Mutation>
Status SegmentImpl::apply_column_update(Mutation mutate) {
  std::unique_lock lock(seg_mtx_);
  persisted_read_state_.reset();
  // Staged changes are private until prepare_column_commit(). On failure
  // discard them without trying to allocate during stack unwinding.
  if (column_change_) return mutate();

  // Direct segment callers keep using this segment even after a failed DDL.
  // Refresh under the same lock and propagate any required offset failure.
  Status result;
  try {
    result = mutate();
  } catch (const std::bad_alloc &) {
    result = ResourceExhausted();
  }
  prepare_column_reads();
  return result;
}

Status SegmentImpl::erase_column_blocks(const std::string &column_name) {
  // update old block, remove column
  std::vector<BlockMeta> &persisted_blocks = segment_meta_->persisted_blocks();
  std::vector<int> will_del_block_idx;
  for (size_t idx = 0; idx < persisted_blocks.size(); idx++) {
    auto &block = persisted_blocks[idx];
    if (block.type() == BlockType::SCALAR) {
      if (block.contain_column(column_name)) {
        if (block.columns_.size() > 1) {
          block.del_column(column_name);
        } else {
          will_del_block_idx.push_back(idx);
        }
      }
    }
  }

  // delete single block
  std::vector<int> will_del_block_ids;
  for (int i = static_cast<int>(will_del_block_idx.size()) - 1; i >= 0; i--) {
    int idx = will_del_block_idx[i];
    auto &block = persisted_blocks[idx];
    will_del_block_ids.push_back(block.id_);
    persisted_blocks.erase(persisted_blocks.begin() + idx);
  }

  std::vector<int> will_del_local_block_idx;
  auto &local_blocks = get_persist_block_metas(BlockType::SCALAR);
  for (size_t idx = 0; idx < local_blocks.size(); idx++) {
    auto &block = local_blocks[idx];
    if (block.contain_column(column_name)) {
      if (block.columns_.size() == 1) {
        will_del_local_block_idx.push_back(idx);
      }
    }
  }

  for (int idx = static_cast<int>(will_del_local_block_idx.size()) - 1;
       idx >= 0; idx--) {
    int local_idx = will_del_local_block_idx[idx];
    persist_stores_.erase(persist_stores_.begin() + local_idx);
  }

  if (!column_change_ && !options_.enable_mmap_) {
    zvec::ailego::MemoryLimitPool::get_instance().init(
        GlobalConfig::Instance().memory_limit_bytes());
  }

  // delete single column store file
  for (auto block_id : will_del_block_ids) {
    if (column_change_) continue;
    // delete forward store file
    std::string filepath = FileHelper::MakeForwardBlockPath(
        path_, id(), block_id, !options_.enable_mmap_);
    if (!FileHelper::RemoveFile(filepath)) {
      return Status::InternalError("remove ", filepath, " failed");
    } else {
      LOG_INFO("remove scalar store file: %s success", filepath.c_str());
    }
  }
  return Status::OK();
}

Status SegmentImpl::add_column(FieldSchema::Ptr column_schema,
                               const std::string &expression,
                               const AddColumnOptions & /*options*/) try {
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }

  global_init();

  std::vector<std::shared_ptr<arrow::Field>> fields;
  arrow::Status status =
      ConvertCollectionSchemaToArrowFields(collection_schema_, &fields);
  if (!status.ok()) {
    return ColumnArrowError(status,
                            "ConvertCollectionSchemaToArrowFields failed:",
                            StatusCode::INVALID_ARGUMENT);
  }
  auto physic_schema = std::make_shared<arrow::Schema>(fields);

  auto &scalar_blocks = get_persist_block_metas(BlockType::SCALAR);
  if (scalar_blocks.empty()) {
    return Status::NotSupported(
        "Add column is not supported for empty scalar segment");
  }

  std::shared_ptr<arrow::Field> arrow_field;
  status = ConvertFieldSchemaToArrowField(column_schema.get(), &arrow_field);
  if (!status.ok()) {
    return ColumnArrowError(status, "ConvertFieldSchemaToArrowField failed:",
                            StatusCode::INVALID_ARGUMENT);
  }

  // write new column
  const std::string &filter_column = scalar_blocks[0].columns()[0];
  std::vector<BlockMeta> filter_column_blocks;
  std::copy_if(scalar_blocks.begin(), scalar_blocks.end(),
               std::back_inserter(filter_column_blocks),
               [&filter_column](const BlockMeta &block) {
                 return block.contain_column(filter_column);
               });

  std::shared_ptr<arrow::ChunkedArray> new_column;
  auto expected_type = arrow_field->type();
  if (expression.empty()) {
    if (!column_schema->nullable()) {
      return Status::InvalidArgument(
          "Add column is not supported for non-nullable column");
    }
    int64_t total_doc_count = 0;
    for (const auto &block : filter_column_blocks) {
      total_doc_count += block.doc_count_;
    }
    arrow::Result<std::shared_ptr<arrow::Array>> result =
        arrow::MakeArrayOfNull(expected_type, total_doc_count);
    if (!result.ok()) {
      return ColumnArrowError(result.status(), "MakeArrayOfNull failed: ");
    }
    auto array = result.ValueOrDie();
    new_column = std::make_shared<arrow::ChunkedArray>(
        std::vector<std::shared_ptr<arrow::Array>>{array});

  } else {
    // Parse Simple sql expression
    auto p_result = ParseToExpression(expression, physic_schema);
    if (!p_result.ok()) {
      return ColumnArrowError(p_result.status(), "parse expression failed:",
                              StatusCode::INVALID_ARGUMENT);
    }
    auto expr = p_result.ValueOrDie();

    auto result = ReadBlocksAsTable(scalar_blocks, path_, segment_meta_->id(),
                                    !options_.enable_mmap_);
    if (!result.ok()) {
      return ColumnArrowError(result.status());
    }
    auto table = std::move(result).ValueOrDie();
    auto eval_result = EvaluateExpressionOnTable(table, column_schema->name(),
                                                 expr, expected_type);
    if (!eval_result.ok()) {
      return ColumnArrowError(eval_result.status(),
                              "evaluate expression failed:");
    }
    auto result_table = eval_result.ValueOrDie();
    if (result_table->num_columns() != 1) {
      return Status::InvalidArgument(
          "Expression result must have exactly one column");
    }
    new_column = result_table->column(0);
  }

  std::vector<BlockMeta> new_blocks;
  auto written = WriteColumnInBlocks(
      column_schema->name(), new_column, filter_column_blocks, path_,
      segment_meta_->id(),
      [this]() { return allocate_column_block(BlockType::SCALAR); },
      !options_.enable_mmap_, &new_blocks);
  CHECK_RETURN_STATUS(written);

  std::vector<BaseForwardStore::Ptr> new_stores;
  new_stores.reserve(new_blocks.size());
  for (auto &block : new_blocks) {
    auto forward_path = FileHelper::MakeForwardBlockPath(
        path_, segment_meta_->id(), block.id_, !options_.enable_mmap_);

    BaseForwardStore::Ptr forward_store;
    if (options_.enable_mmap_) {
      forward_store = std::make_shared<MmapForwardStore>(forward_path);
    } else {
      forward_store = std::make_shared<BufferPoolForwardStore>(forward_path);
    }
    auto s = forward_store->open();
    CHECK_RETURN_STATUS(s);
    new_stores.push_back(std::move(forward_store));
  }


  // create persist scalar indexer
  if (column_schema->has_invert_index()) {
    if (invert_indexers_) {
      auto s = reopen_invert_indexer();
      CHECK_RETURN_STATUS(s);

      s = invert_indexers_->create_column_indexer(*column_schema);
      CHECK_RETURN_STATUS(s);
    } else {
      auto allocated = allocate_column_block(BlockType::SCALAR_INDEX);
      if (!allocated) return allocated.error();
      auto new_block_id = *allocated;
      std::string new_invert_index_path =
          FileHelper::MakeInvertIndexPath(path_, id(), new_block_id);

      invert_indexers_ = InvertedIndexer::CreateAndOpen(
          collection_schema_->name(), new_invert_index_path, true,
          {*column_schema}, false);
      if (!invert_indexers_) {
        LOG_ERROR("Failed to create scalar indexer");
        return Status::InternalError("Failed to create scalar indexer");
      }

      // update segment meta
      BlockMeta block;
      block.set_id(new_block_id);
      block.set_type(BlockType::SCALAR_INDEX);
      block.set_doc_count(new_column->length());
      block.set_min_doc_id(doc_ids_->front());
      block.set_max_doc_id(doc_ids_->back());
      block.set_columns({column_schema->name()});

      segment_meta_->add_persisted_block(block);
    }

    auto column_indexer = (*invert_indexers_)[column_schema->name()];
    auto s = insert_array_to_invert_indexer(column_schema, new_column,
                                            &column_indexer);
    CHECK_RETURN_STATUS(s);
    s = invert_indexers_->seal({column_schema->name()});
    CHECK_RETURN_STATUS(s);
  }

  return apply_column_update([&]() -> Status {
    // create and append persist scalar indexer
    for (size_t i = 0; i < new_blocks.size(); ++i) {
      persist_stores_.push_back(std::move(new_stores[i]));
      segment_meta_->add_persisted_block(new_blocks[i]);
    }
    // collection_schema append new field
    auto s = collection_schema_->add_field(column_schema);
    CHECK_RETURN_STATUS(s);
    invalidate_fetch_projection();

    return sync_invert_columns();
  });
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}


Status SegmentImpl::alter_column(const std::string &column_name,
                                 const FieldSchema::Ptr &new_column_schema,
                                 const AlterColumnOptions & /*options*/) try {
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }

  global_init();

  auto old_field_schema = collection_schema_->get_forward_field(column_name);
  if (!old_field_schema) {
    return Status::NotFound("Column not found: " + column_name);
  }

  std::string new_column_name = new_column_schema->name();
  std::shared_ptr<arrow::Field> new_arrow_field;
  auto as =
      ConvertFieldSchemaToArrowField(new_column_schema.get(), &new_arrow_field);
  if (!as.ok()) {
    return ColumnArrowError(as, "ConvertFieldSchemaToArrowField failed: ");
  }

  auto &scalar_blocks = get_persist_block_metas(BlockType::SCALAR);
  if (scalar_blocks.empty()) {
    return Status::NotSupported(
        "Add column is not supported for empty scalar segment");
  }

  std::vector<BlockMeta> filter_column_blocks;
  for (const auto &block : scalar_blocks) {
    if (block.contain_column(column_name)) {
      filter_column_blocks.push_back(block);
    }
  }

  auto result = ReadBlocksAsTable(filter_column_blocks, path_,
                                  segment_meta_->id(), !options_.enable_mmap_);
  if (!result.ok()) {
    return ColumnArrowError(result.status());
  }
  auto table = std::move(result).ValueOrDie();

  arrow::compute::Expression expr =
      arrow::compute::field_ref(old_field_schema->name());
  auto eval_result = EvaluateExpressionOnTable(table, new_column_name, expr,
                                               new_arrow_field->type());
  if (!eval_result.ok()) {
    return ColumnArrowError(eval_result.status(),
                            "evaluate expression failed:");
  }
  auto result_table = eval_result.ValueOrDie();
  if (result_table->num_columns() != 1) {
    return Status::InvalidArgument(
        "Expression result must have exactly one column");
  }
  auto new_column = result_table->column(0);

  std::vector<BlockMeta> new_blocks;
  auto written = WriteColumnInBlocks(
      new_column_name, new_column, filter_column_blocks, path_,
      segment_meta_->id(),
      [this]() { return allocate_column_block(BlockType::SCALAR); },
      !options_.enable_mmap_, &new_blocks);
  CHECK_RETURN_STATUS(written);

  std::vector<BaseForwardStore::Ptr> new_stores;
  new_stores.reserve(new_blocks.size());
  for (auto &block : new_blocks) {
    auto forward_path = FileHelper::MakeForwardBlockPath(
        path_, segment_meta_->id(), block.id_, !options_.enable_mmap_);

    BaseForwardStore::Ptr forward_store;
    if (options_.enable_mmap_) {
      forward_store = std::make_shared<MmapForwardStore>(forward_path);
    } else {
      forward_store = std::make_shared<BufferPoolForwardStore>(forward_path);
    }
    auto s = forward_store->open();
    CHECK_RETURN_STATUS(s);
    new_stores.push_back(std::move(forward_store));
  }


  if (new_column_schema->has_invert_index()) {
    if (invert_indexers_) {
      auto s = reopen_invert_indexer();
      CHECK_RETURN_STATUS(s);

      if (old_field_schema->has_invert_index()) {
        s = invert_indexers_->remove_column_indexer(column_name);
        CHECK_RETURN_STATUS(s);
      }

      s = invert_indexers_->create_column_indexer(*new_column_schema);
      CHECK_RETURN_STATUS(s);
    } else {
      auto allocated = allocate_column_block(BlockType::SCALAR_INDEX);
      if (!allocated) return allocated.error();
      auto new_block_id = *allocated;
      std::string new_invert_index_path =
          FileHelper::MakeInvertIndexPath(path_, id(), new_block_id);

      invert_indexers_ = InvertedIndexer::CreateAndOpen(
          collection_schema_->name(), new_invert_index_path, true,
          {*new_column_schema}, false);
      if (!invert_indexers_) {
        LOG_ERROR("Failed to create scalar indexer");
        return Status::InternalError("Failed to create scalar indexer");
      }

      // update segment meta
      BlockMeta block;
      block.set_id(new_block_id);
      block.set_type(BlockType::SCALAR_INDEX);
      block.set_doc_count(new_column->length());
      block.set_min_doc_id(doc_ids_->front());
      block.set_max_doc_id(doc_ids_->back());
      block.set_columns({new_column_schema->name()});

      segment_meta_->add_persisted_block(block);
    }

    // insert data into new invert indexer
    auto column_indexer = (*invert_indexers_)[new_column_schema->name()];
    auto s = insert_array_to_invert_indexer(new_column_schema, new_column,
                                            &column_indexer);
    CHECK_RETURN_STATUS(s);
    s = invert_indexers_->seal({new_column_schema->name()});
    CHECK_RETURN_STATUS(s);
  } else if (old_field_schema->has_invert_index()) {
    auto s = remove_invert_column(column_name);
    CHECK_RETURN_STATUS(s);
  }

  return apply_column_update([&]() -> Status {
    auto removed = erase_column_blocks(column_name);
    CHECK_RETURN_STATUS(removed);

    // create and append persist scalar indexer
    for (size_t i = 0; i < new_blocks.size(); ++i) {
      persist_stores_.push_back(std::move(new_stores[i]));
      segment_meta_->add_persisted_block(new_blocks[i]);
    }
    // collection_schema append new field
    auto alter_status =
        collection_schema_->alter_field(column_name, new_column_schema);
    CHECK_RETURN_STATUS(alter_status);
    invalidate_fetch_projection();

    return sync_invert_columns();
  });
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status SegmentImpl::drop_column(const std::string &column_name) try {
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }

  return apply_column_update([&]() -> Status {
    auto removed = erase_column_blocks(column_name);
    CHECK_RETURN_STATUS(removed);

    auto old_field_schema = collection_schema_->get_forward_field(column_name);
    if (old_field_schema->has_invert_index()) {
      auto s = remove_invert_column(column_name);
      CHECK_RETURN_STATUS(s);
    }

    // collection_schema append new field
    auto alter_status = collection_schema_->drop_field(column_name);
    CHECK_RETURN_STATUS(alter_status);
    invalidate_fetch_projection();

    return sync_invert_columns();
  });
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

////////////////////////////////////////////////////////////////////////////////////
// Private methods implementation
////////////////////////////////////////////////////////////////////////////////////


void SegmentImpl::fresh_persist_block_offset() {
  PersistedBlocks<int> offsets;
  PersistedBlocks<BlockMeta> metas;
  build_persist_block_offsets(*segment_meta_, offsets, metas);
  persist_block_offsets_ = std::move(offsets);
  persist_block_metas_ = std::move(metas);
}

void SegmentImpl::build_persist_block_offsets(
    const SegmentMeta &segment_meta, PersistedBlocks<int> &offsets,
    PersistedBlocks<BlockMeta> &metas) {
  using ColumnBlocks = std::unordered_map<std::string, std::vector<BlockMeta>>;
  using ColumnOffsets = std::unordered_map<std::string, std::vector<int>>;
  const auto scalar = static_cast<size_t>(BlockType::SCALAR);
  auto &scalar_blocks = std::get<std::vector<BlockMeta>>(metas[scalar]);
  segment_detail::InitPersistBlockContainers(metas);
  segment_detail::InitPersistBlockContainers(offsets);
  for (const auto &block : segment_meta.persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      scalar_blocks.push_back(block);
    } else if (block.type() == BlockType::VECTOR_INDEX ||
               block.type() == BlockType::VECTOR_INDEX_QUANTIZE) {
      if (block.columns().size() != 1) {
        LOG_ERROR("Add block meta: %s failed, block.columns.size != 1",
                  block.to_string().c_str());
        continue;
      }
      auto index = static_cast<size_t>(block.type());
      std::get<ColumnBlocks>(metas[index])[block.columns().front()].push_back(
          block);
    }
  }
  if (!scalar_blocks.empty() && !scalar_blocks.front().columns().empty()) {
    auto &scalar_offsets = std::get<std::vector<int>>(offsets[scalar]);
    const auto &column = scalar_blocks.front().columns().front();
    scalar_offsets.reserve(scalar_blocks.size());
    int offset = 0;
    for (const auto &block : scalar_blocks) {
      if (!block.contain_column(column)) continue;
      scalar_offsets.push_back(offset);
      offset += static_cast<int>(block.doc_count());
    }
  }
  for (const auto type :
       {BlockType::VECTOR_INDEX, BlockType::VECTOR_INDEX_QUANTIZE}) {
    const auto index = static_cast<size_t>(type);
    auto &column_offsets = std::get<ColumnOffsets>(offsets[index]);
    for (const auto &[column, blocks] : std::get<ColumnBlocks>(metas[index])) {
      auto &output = column_offsets[column];
      output.reserve(blocks.size());
      int offset = 0;
      for (const auto &block : blocks) {
        output.push_back(offset);
        offset += static_cast<int>(block.doc_count());
      }
    }
  }
}

Result<SegmentImpl::PersistedReadStatePtr>
SegmentImpl::build_persisted_read_state() const {
  const bool sealed =
      !memory_store_ && !segment_meta_->has_writing_forward_block();
  if (!options_.enable_mmap_ || (!sealed && !options_.read_only_)) {
    return PersistedReadStatePtr{};
  }

  const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
  if (blocks.size() != persist_stores_.size() ||
      (sealed && blocks.empty() && !doc_ids_->empty())) {
    return tl::make_unexpected(
        Status::InternalError("Incomplete IPC forward stores"));
  }
  arrow::FieldVector fields;
  auto status =
      ConvertCollectionSchemaToArrowFields(collection_schema_, &fields);
  if (!status.ok()) {
    return tl::make_unexpected(Status::InvalidArgument(status.ToString()));
  }
  auto schema = arrow::schema(fields);
  std::vector<arrow::ArrayVector> chunks(fields.size());
  std::vector<arrow::Status> errors(fields.size());
  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto table = persist_stores_[b]->get_table();
    if (!table ||
        table->num_rows() != static_cast<int64_t>(blocks[b].doc_count_)) {
      return tl::make_unexpected(Status::InternalError(
          "Incomplete IPC forward block ", blocks[b].id()));
    }
    // DDL can replace a column with separate blocks. Only the names still
    // owned by this block contribute chunks, in segment row order.
    for (const auto &name : blocks[b].columns()) {
      const int index = schema->GetFieldIndex(name);
      if (index < 0) continue;
      const auto array = table->GetColumnByName(name);
      if (!array || !array->type()->Equals(*fields[index]->type())) {
        errors[index] = arrow::Status::Invalid(
            "Missing or mistyped forward column: ", name);
        continue;
      }
      auto &parts = chunks[index];
      parts.insert(parts.end(), array->chunks().begin(), array->chunks().end());
    }
  }

  auto next = std::make_shared<PersistedReadState>();
  next->owning_views = sealed;
  next->num_rows = static_cast<int64_t>(doc_ids_->size());
  ForwardColumn::ChunkLayouts forward_layouts;
  std::map<std::vector<uint64_t>, size_t> layouts;
  size_t fetchable = 0;
  for (size_t i = 0; i < fields.size(); ++i) {
    auto &column = next->columns[fields[i]->name()];
    if (!errors[i].ok()) {
      column.forward = errors[i];
      continue;
    }
    column.data = std::make_shared<arrow::ChunkedArray>(std::move(chunks[i]),
                                                        fields[i]->type());
    if (sealed) {
      // Keep field errors local to projections that actually request them.
      column.forward = ForwardColumn::Make(fields[i], column.data,
                                           next->num_rows, forward_layouts);
    }
    if (!options_.read_only_ || !column.forward.ok() ||
        column.data->num_chunks() == 0 ||
        static_cast<uint64_t>(column.data->length()) !=
            segment_meta_->doc_count()) {
      continue;
    }
    std::vector<uint64_t> offsets{0};
    offsets.reserve(column.data->num_chunks() + 1);
    for (const auto &chunk : column.data->chunks()) {
      offsets.push_back(offsets.back() + chunk->length());
    }
    auto [it, inserted] = layouts.emplace(offsets, layouts.size());
    if (inserted) next->fetch_offsets.push_back(std::move(offsets));
    column.fetch_layout = it->second;
    ++fetchable;
  }
  next->common_fetch_layout = fetchable == fields.size() && layouts.size() == 1;
  if (sealed) {
    next->columns[LOCAL_ROW_ID].forward = ForwardColumn::MakeRowId(
        arrow::field(LOCAL_ROW_ID, arrow::uint64(), false), next->num_rows);
    if (delete_store_) {
      const auto &ids = next->columns.at(GLOBAL_DOC_ID).forward;
      if (!ids.ok()) {
        next->deletion_filter = ids.status();
      } else if (SealedDeletionFilter::Supports(**ids)) {
        next->deletion_filter =
            std::make_shared<SealedDeletionFilter>(*ids, delete_store_);
      }
    }
  }
  return PersistedReadStatePtr{std::move(next)};
}

void SegmentImpl::publish_persisted_read_state() {
  // Release the old state before building so its buffers never outlive the
  // schema and blocks they describe.
  persisted_read_state_.reset();
  const ailego::ElapsedTime elapsed;
  Result<PersistedReadStatePtr> built;
  // Offsets are required for locked fetch. The mapped fast path is optional.
  try {
    built = build_persisted_read_state();
  } catch (const std::bad_alloc &) {
    return;
  } catch (const std::exception &error) {
    LOG_WARN("Using locked fetch for segment[%d]: %s", id(), error.what());
    return;
  }
  if (!built.has_value()) {
    LOG_WARN(
        "Persisted forward read state unavailable for segment[%d], using "
        "locked fetch: %s",
        id(), built.error().message().c_str());
    return;
  }
  persisted_read_state_ = std::move(built.value());
  if (persisted_read_state_) {
    LOG_INFO(
        "Prepared persisted forward read state: segment[%d] columns[%zu] "
        "rows[%lld] owning_views[%d] cost[%llu us]",
        id(), persisted_read_state_->columns.size(),
        static_cast<long long>(persisted_read_state_->num_rows),
        persisted_read_state_->owning_views,
        static_cast<unsigned long long>(elapsed.micro_seconds()));
  }
}

int SegmentImpl::find_persist_block_id(BlockType type, int segment_doc_id,
                                       const std::string &col_name,
                                       int *out_offset_idx) const {
  size_t type_index = static_cast<size_t>(type);

  auto visitor = [segment_doc_id, col_name,
                  out_offset_idx](const auto &blocks) -> int {
    using T = std::decay_t<decltype(blocks)>;
    int current_offset = 0;

    if constexpr (std::is_same_v<T, std::vector<BlockMeta>>) {
      if (!blocks.empty()) {
        std::string filter_column = col_name;
        if (col_name.empty() || col_name == GLOBAL_DOC_ID ||
            col_name == USER_ID) {
          filter_column = blocks[0].columns()[0];
        }
        int offset_idx = -1;
        for (size_t block_idx = 0; block_idx < blocks.size(); block_idx++) {
          const auto &block = blocks[block_idx];
          if (!block.contain_column(filter_column)) {
            continue;
          }
          offset_idx++;
          if (segment_doc_id >= current_offset &&
              segment_doc_id <
                  current_offset + static_cast<int>(block.doc_count_)) {
            if (out_offset_idx) {
              *out_offset_idx = offset_idx;
            }
            return static_cast<int>(block_idx);
          }
          current_offset += static_cast<int>(block.doc_count_);
        }
      }
    } else if constexpr (std::is_same_v<
                             T, std::unordered_map<std::string,
                                                   std::vector<BlockMeta>>>) {
      for (const auto &[column_name, block_list] : blocks) {
        if (!column_name.empty() && column_name != col_name) {
          continue;
        }

        current_offset = 0;
        for (size_t block_idx = 0; block_idx < block_list.size(); block_idx++) {
          const auto &block = block_list[block_idx];
          if (segment_doc_id >= current_offset &&
              segment_doc_id <
                  current_offset + static_cast<int>(block.doc_count_)) {
            return static_cast<int>(block_idx);
          }
          current_offset += static_cast<int>(block.doc_count_);
        }
      }
    }

    return -1;
  };

  return std::visit(visitor, persist_block_metas_[type_index]);
}

const std::vector<int> &SegmentImpl::get_persist_block_offsets(
    BlockType type, const std::string &col_name) const {
  size_t type_index = static_cast<size_t>(type);

  auto visitor = [&col_name](const auto &offsets) -> const std::vector<int> & {
    using T = std::decay_t<decltype(offsets)>;

    static const std::vector<int> empty_offsets;

    if constexpr (std::is_same_v<T, std::vector<int>>) {
      return offsets;
    } else if constexpr (std::is_same_v<T,
                                        std::unordered_map<std::string,
                                                           std::vector<int>>>) {
      auto it = offsets.find(col_name);
      if (it != offsets.end()) {
        return it->second;
      }
    }

    return empty_offsets;
  };

  return std::visit(visitor, persist_block_offsets_[type_index]);
}

const std::vector<BlockMeta> &SegmentImpl::get_persist_block_metas(
    BlockType type, const std::string &col_name) const {
  size_t type_index = static_cast<size_t>(type);

  auto visitor =
      [&col_name](const auto &metas) -> const std::vector<BlockMeta> & {
    using T = std::decay_t<decltype(metas)>;

    static const std::vector<BlockMeta> empty_metas;

    if constexpr (std::is_same_v<T, std::vector<BlockMeta>>) {
      return metas;
    } else if constexpr (std::is_same_v<
                             T, std::unordered_map<std::string,
                                                   std::vector<BlockMeta>>>) {
      auto it = metas.find(col_name);
      if (it != metas.end()) {
        return it->second;
      }
    }

    return empty_metas;
  };

  return std::visit(visitor, persist_block_metas_[type_index]);
}

Status SegmentImpl::load_persist_scalar_blocks() {
  doc_ids_->reserve(segment_meta_->doc_count());
  for (const auto &block : segment_meta_->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      auto forward_path = FileHelper::MakeForwardBlockPath(
          path_, segment_meta_->id(), block.id_, !options_.enable_mmap_);

      BaseForwardStore::Ptr forward_store;
      if (options_.enable_mmap_) {
        forward_store = std::make_shared<MmapForwardStore>(forward_path);
      } else {
        forward_store = std::make_shared<BufferPoolForwardStore>(forward_path);
      }
      auto s = forward_store->open();
      CHECK_RETURN_STATUS(s);
      persist_stores_.push_back(forward_store);

      if (!block.contain_column(GLOBAL_DOC_ID)) {
        continue;
      }
      auto rb_reader = forward_store->scan({GLOBAL_DOC_ID});
      while (true) {
        std::shared_ptr<arrow::RecordBatch> batch;
        auto status = rb_reader->ReadNext(&batch);
        if (!status.ok()) {
          LOG_ERROR("Read batch failed: %s", status.message().c_str());
          return Status::InternalError(status.message());
        }

        if (batch == nullptr) {
          break;
        }

        auto uint64_array =
            std::dynamic_pointer_cast<arrow::UInt64Array>(batch->column(0));
        if (!uint64_array) {
          LOG_ERROR("Failed to cast column to UInt64Array");
          return Status::InternalError("Array type mismatch");
        }
        auto *values = uint64_array->raw_values();
        doc_ids_->insert(doc_ids_->end(), values,
                         values + uint64_array->length());
      }
    }
  }

  return Status::OK();
}

Status SegmentImpl::load_scalar_index_blocks(bool create) {
  std::vector<FieldSchema> fields;
  std::vector<std::string> field_names;
  for (const auto &field : collection_schema_->forward_fields()) {
    if (field->index_type() == IndexType::INVERT) {
      fields.push_back(*field);
      field_names.push_back(field->name());
    }
  }

  if (fields.empty()) {
    LOG_INFO("No scalar index found");
    return Status::OK();
  }

  if (create) {
    auto allocated_block_id = allocate_block_id();
    if (!allocated_block_id) return allocated_block_id.error();
    auto block_id = *allocated_block_id;
    auto invert_path = FileHelper::MakeInvertIndexPath(path_, id(), block_id);
    auto collection_name = collection_schema_->name();
    invert_indexers_ = InvertedIndexer::CreateAndOpen(
        collection_name, invert_path, true, fields, options_.read_only_);
    if (!invert_indexers_) {
      LOG_ERROR("Failed to open scalar indexer");
      return Status::InternalError("Failed to open scalar indexer");
    }

    // scalar index block
    segment_meta_->add_persisted_block(
        BlockMeta{block_id, BlockType::SCALAR_INDEX, 0, 0, 0, field_names});

    return Status::OK();
  } else {
    for (const auto &block : segment_meta_->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR_INDEX) {
        auto block_id = block.id();
        auto invert_path =
            FileHelper::MakeInvertIndexPath(path_, id(), block_id);
        auto collection_name = collection_schema_->name();
        invert_indexers_ = InvertedIndexer::CreateAndOpen(
            collection_name, invert_path, false, fields, options_.read_only_);
        if (!invert_indexers_) {
          LOG_ERROR("Failed to open scalar indexer");
          return Status::InternalError("Failed to open scalar indexer");
        }
        return Status::OK();
      }
    }

    if (invert_indexers_ == nullptr) {
      LOG_ERROR("No scalar index found");
      return Status::NotFound("No scalar index found");
    }
  }
  return Status::OK();
}

Status SegmentImpl::load_vector_index_blocks() {
  for (const auto &block : segment_meta_->persisted_blocks()) {
    if (block.type() == BlockType::VECTOR_INDEX ||
        block.type() == BlockType::VECTOR_INDEX_QUANTIZE) {
      // vector block only contained 1 column
      auto column = block.columns()[0];

      FieldSchema new_field_params =
          *collection_schema_->get_vector_field(column);

      auto vector_index_params = std::dynamic_pointer_cast<VectorIndexParams>(
          new_field_params.index_params());
      if (block.type_ == BlockType::VECTOR_INDEX) {
        if (vector_index_params->quantize_type() != QuantizeType::UNDEFINED ||
            !segment_meta_->vector_indexed(column)) {
          new_field_params.set_index_params(MakeDefaultVectorIndexParams(
              vector_index_params->metric_type(),
              vector_index_params->use_flat_contiguous_memory(),
              segment_detail::FlatStorageDataTypeForField(
                  new_field_params.data_type(),
                  vector_index_params->flat_data_type())));
        }
      } else {
        if (!segment_meta_->vector_indexed(column)) {
          new_field_params.set_index_params(MakeDefaultQuantVectorIndexParams(
              vector_index_params->metric_type(),
              vector_index_params->quantize_type(),
              vector_index_params->quantizer_param()));
        }
      }

      std::string index_path;
      if (block.type_ == BlockType::VECTOR_INDEX) {
        index_path = FileHelper::MakeVectorIndexPath(
            path_, column, segment_meta_->id(), block.id_);

      } else {
        index_path = FileHelper::MakeQuantizeVectorIndexPath(
            path_, column, segment_meta_->id(), block.id_);
      }

      auto vector_indexer =
          std::make_shared<VectorColumnIndexer>(index_path, new_field_params);
      auto s = vector_indexer->open(vector_column_params::ReadOptions{
          options_.enable_mmap_, false, true});
      CHECK_RETURN_STATUS(s);

      if (block.type_ == BlockType::VECTOR_INDEX) {
        auto it = vector_indexers_.find(column);
        if (it == vector_indexers_.end()) {
          std::vector<VectorColumnIndexer::Ptr> vector_indexers;
          vector_indexers.push_back(vector_indexer);
          vector_indexers_.emplace(column, std::move(vector_indexers));
        } else {
          it->second.push_back(vector_indexer);
        }
      } else {
        auto it = quant_vector_indexers_.find(column);
        if (it == quant_vector_indexers_.end()) {
          std::vector<VectorColumnIndexer::Ptr> vector_indexers;
          vector_indexers.push_back(vector_indexer);
          quant_vector_indexers_.emplace(column, std::move(vector_indexers));
        } else {
          it->second.push_back(vector_indexer);
        }
      }
    }
  }
  return Status::OK();
}

VectorColumnIndexer::Ptr SegmentImpl::create_vector_indexer(
    const std::string &field_name, const FieldSchema &field, BlockID block_id,
    bool is_quantized) {
  std::string index_file_path;
  if (is_quantized) {
    index_file_path = FileHelper::MakeQuantizeVectorIndexPath(
        path_, field_name, segment_meta_->id(), block_id);
    quant_memory_vector_block_ids_[field_name] = block_id;
  } else {
    index_file_path = FileHelper::MakeVectorIndexPath(
        path_, field_name, segment_meta_->id(), block_id);
    memory_vector_block_ids_[field_name] = block_id;
  }

  if (FileHelper::FileExists(index_file_path)) {
    LOG_WARN(
        "Index file[%s] already exists (possible crash residue); cleaning and "
        "overwriting.",
        index_file_path.c_str());
    FileHelper::RemoveFile(index_file_path);
  }

  auto vector_indexer =
      std::make_shared<VectorColumnIndexer>(index_file_path, field);
  vector_column_params::ReadOptions options{true, true};
  auto status = vector_indexer->open(options);
  if (!status.ok()) {
    LOG_ERROR("Failed to open vector indexer for field: %s, err: %s",
              field.to_string().c_str(), status.message().c_str());
    return nullptr;
  }
  return vector_indexer;
}

Status SegmentImpl::init_memory_components() {
  // Caller holds seg_mtx_ exclusively (Insert paths, recover).

  // Roll back any partially-created components on failure so a failed init
  // leaves memory_store_ null (the caller's `if (!memory_store_)` retry guard
  // depends on it) and never gets flushed on close.
  bool committed = false;
  AILEGO_DEFER([&]() {
    if (!committed) {
      memory_store_.reset();
      memory_vector_indexers_.clear();
      quant_memory_vector_indexers_.clear();
    }
  });
  // init memory block id
  auto &mem_block = segment_meta_->writing_forward_block().value();

  // create and open memory forward block
  auto mem_path = FileHelper::MakeForwardBlockPath(seg_path_, mem_block.id_,
                                                   !options_.enable_mmap_);
  if (FileHelper::FileExists(mem_path)) {
    LOG_WARN(
        "ForwardBlock file[%s] already exists (possible crash residue); "
        "cleaning and overwriting.",
        mem_path.c_str());
    FileHelper::RemoveFile(mem_path);
  }
  memory_store_ = std::make_shared<MemForwardStore>(
      collection_schema_, mem_path,
      options_.enable_mmap_ ? FileFormat::IPC : FileFormat::PARQUET,
      options_.max_buffer_size_);
  auto s = memory_store_->open();
  CHECK_RETURN_STATUS(s);

  // create and open memory vector indexer
  for (const auto &field : collection_schema_->vector_fields()) {
    auto index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());

    FieldSchema normal_field(*field);
    normal_field.set_index_params(MakeDefaultVectorIndexParams(
        index_params->metric_type(), index_params->use_flat_contiguous_memory(),
        segment_detail::FlatStorageDataTypeForField(
            field->data_type(), index_params->flat_data_type())));
    auto allocated_block_id = allocate_block_id();
    if (!allocated_block_id) return allocated_block_id.error();
    auto block_id = *allocated_block_id;
    auto vector_indexer =
        create_vector_indexer(field->name(), normal_field, block_id);
    if (!vector_indexer) {
      return Status::InternalError("Create vector column indexer failed: ",
                                   field->name());
    }
    memory_vector_indexers_.insert({field->name(), vector_indexer});

    if (!NeedsQuantizedWriter(index_params->quantize_type())) continue;
    allocated_block_id = allocate_block_id();
    if (!allocated_block_id) return allocated_block_id.error();
    block_id = *allocated_block_id;
    FieldSchema normal_quant_field(*field);
    normal_quant_field.set_index_params(MakeDefaultQuantVectorIndexParams(
        index_params->metric_type(), index_params->quantize_type(),
        index_params->quantizer_param()));
    auto quant_vector_indexer = create_vector_indexer(
        field->name(), normal_quant_field, block_id, true);

    if (!quant_vector_indexer) {
      return Status::InternalError("Create vector column indexer failed: ",
                                   field->name());
    }
    quant_memory_vector_indexers_.insert({field->name(), quant_vector_indexer});
  }

  committed = true;
  return Status::OK();
}

Status SegmentImpl::open_indexes() {
  auto s = load_scalar_index_blocks();
  CHECK_RETURN_STATUS(s);
  s = open_fts_indexers(false);
  CHECK_RETURN_STATUS(s);
  if ((invert_indexers_ && invert_indexers_->has_sealed_column()) ||
      (fts_indexer_ && fts_indexer_->has_sealed_field())) {
    sealing_started_ = true;
  }
  return load_vector_index_blocks();
}

Status SegmentImpl::recover() {
  const auto &block = segment_meta_->writing_forward_block().value();
  const auto first_replay_id = block.min_doc_id();
  doc_id_allocator_.store(first_replay_id);
  const auto wal_file_path = FileHelper::MakeWalPath(path_, id(), block.id_);
  const auto presence = segment_detail::CheckPath(wal_file_path);
  if (presence == segment_detail::Presence::Error) {
    return Status::InternalError("Cannot inspect WAL ", wal_file_path);
  }
  if (presence == segment_detail::Presence::NotFound) return open_indexes();

  WalFilePtr wal;
  WalOptions options;
  options.read_only = options_.read_only_;
  options.sync_interval_ms = options_.wal_sync_interval_ms_;
  if (WalFile::CreateAndOpen(wal_file_path, options, &wal) != 0) {
    return Status::InternalError("Cannot open WAL file '", wal_file_path,
                                 "' for segment ", id());
  }
  if (wal->prepare_for_read() != 0) {
    return Status::InternalError("Cannot read or validate the WAL header in '",
                                 wal_file_path, "' for segment ", id());
  }
  if (options_.read_only_) {
    if (wal->has_record()) {
      return Status::FailedPrecondition(
          "Collection requires WAL recovery for '", wal_file_path,
          "'. Open the collection with read_only=false and close it before "
          "reopening it in read-only mode.");
    }
    return open_indexes();
  }

  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  size_t record_number = 0;
  size_t inserts = 0, updates = 0, deletes = 0;
  std::unordered_map<std::string, uint64_t> replayed_rows;
  std::unordered_map<uint64_t, uint64_t> replacement_by_predecessor;

  auto recovery_error = [&](size_t record, const Status &error) {
    return Status(error.code(),
                  ailego::StringHelper::Concat(
                      "WAL recovery failed for segment ", id(), " at record ",
                      record, " in '", wal_file_path, "'. ", error.message()));
  };

  // Pass 1 checks each complete record's checksum, document and operation.
  // A local counter simulates ID allocation so we can check predecessor IDs
  // without modifying the segment. An incomplete final record ends the scan.
  //
  // Pass 2 rewinds the WAL, resets the counter and applies the same records
  // in order. Reading twice avoids buffering all documents in memory.
  // A storage failure during replay can still leave partial changes on disk.
  //
  // With two passes we can detect corruption before updating the collection.
  // The first pass must be read-only because earlier updates could persist even
  // if a later record is corrupt and opening the collection fails.
  bool has_row_mutation = false;
  auto unchecked_fts = collection_schema_->fts_fields();
  for (bool replay : {false, true}) {
    if (replay) {
      if (wal->prepare_for_read() != 0) {
        return Status::InternalError("Cannot rewind WAL file '", wal_file_path,
                                     "' to replay segment ", id());
      }
      // Never open the old mutable databases before validating the entire
      // WAL. They may contain unpublished rows, or be missing mid-recovery.
      if (has_row_mutation) {
        auto s = SegmentHelper::RebuildWritingIndexes(
            *collection_schema_, *segment_meta_, seg_path_, persist_stores_,
            doc_ids_->size());
        CHECK_RETURN_STATUS(s);
      }
      auto s = open_indexes();
      CHECK_RETURN_STATUS(s);
    }
    uint64_t next_doc_id = first_replay_id;
    record_number = 0;
    while (true) {
      auto result = read_wal_document(*wal, &next_doc_id);
      if (!result) return recovery_error(record_number + 1, result.error());
      const auto &doc = *result;
      if (!doc) break;
      ++record_number;
      if (!replay) {
        if (doc->get_operator() == Operator::DELETE) continue;
        has_row_mutation = true;
        // Resolve each required pipeline once, using the schema alone.
        for (auto it = unchecked_fts.begin(); it != unchecked_fts.end();) {
          if (!doc->has_value((*it)->name())) {
            ++it;
            continue;
          }
          auto params =
              std::dynamic_pointer_cast<FtsIndexParams>((*it)->index_params());
          if (!params) return Status::InternalError("Missing FTS parameters");
          auto pipeline = detail::AcquireFtsPipeline(*params);
          if (!pipeline) return recovery_error(record_number, pipeline.error());
          it = unchecked_fts.erase(it);
        }
        continue;
      }

      Status status;
      const auto op = doc->get_operator();
      if (op != Operator::DELETE) {
        const auto wal_doc_id = doc->doc_id();
        auto [row, first] = replayed_rows.try_emplace(doc->pk_ref(), 0);
        // A write can reach the WAL and fail before updating the ID map.
        // Its retry must replace the row replay just rebuilt for this key.
        if (!first) {
          doc->set_doc_id(row->second);
        }
        status = first && op == Operator::INSERT ? internal_insert(*doc)
                                                 : internal_update(*doc);
        row->second = doc->doc_id();
        if (op == Operator::UPDATE) {
          replacement_by_predecessor[wal_doc_id] = doc->doc_id();
          ++updates;
        } else {
          ++inserts;
        }
      } else {
        if (doc->pk_ref().empty()) {
          auto row = replacement_by_predecessor.find(doc->doc_id());
          if (row != replacement_by_predecessor.end()) {
            doc->set_doc_id(row->second);
          }
        } else if (auto row = replayed_rows.find(doc->pk_ref());
                   row != replayed_rows.end()) {
          doc->set_doc_id(row->second);
          replayed_rows.erase(row);
        }
        status = internal_delete(*doc);
        ++deletes;
      }

      if (!status.ok()) {
        return recovery_error(record_number, status);
      }
    }
  }

  LOG_INFO(
      "WAL recovery completed: path[%s], segment[%d], total[%zu], "
      "insert[%zu], update[%zu], delete[%zu]",
      wal_file_path.c_str(), id(), record_number, inserts, updates, deletes);

  wal_file_ = std::move(wal);
  return Status::OK();
}

Result<Doc::Ptr> SegmentImpl::read_wal_document(WalFile &wal,
                                                uint64_t *next_doc_id) const
    try {
  auto record = wal.next();
  if (!record) return tl::make_unexpected(record.error());
  if (!*record) return Doc::Ptr{};

  const auto &bytes = **record;
  auto doc = Doc::deserialize(reinterpret_cast<const uint8_t *>(bytes.data()),
                              bytes.size());
  if (!doc) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot decode the document payload (", bytes.size(), " bytes)."));
  }

  const auto op = doc->get_operator();
  if (op != Operator::INSERT && op != Operator::UPDATE &&
      op != Operator::DELETE) {
    const auto operation = op == Operator::UPSERT
                               ? "UPSERT"
                               : std::to_string(static_cast<uint32_t>(op));
    return tl::make_unexpected(Status::NotSupported(
        "Cannot replay ", operation, ". Expected INSERT, UPDATE, or DELETE."));
  }
  if (op != Operator::INSERT && doc->doc_id() >= *next_doc_id) {
    return tl::make_unexpected(
        Status::InternalError(op == Operator::UPDATE ? "UPDATE" : "DELETE",
                              " references document ID ", doc->doc_id(),
                              ". Expected an ID below ", *next_doc_id, "."));
  }
  if (op != Operator::DELETE) {
    auto status = doc->validate_and_sanitize(collection_schema_);
    if (!status.ok()) {
      return tl::make_unexpected(Status::InternalError(status.message()));
    }
    ++*next_doc_id;
  }
  return doc;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(
      Status(StatusCode::RESOURCE_EXHAUSTED,
             "Insufficient memory to decode the document."));
} catch (const std::exception &error) {
  return tl::make_unexpected(
      Status::InternalError("Cannot decode the document. ", error.what()));
}

Status SegmentImpl::append_wal(const Doc &doc) {
  if (fts_indexer_) {
    auto s = fts_indexer_->prepare_write(doc);
    CHECK_RETURN_STATUS(s);
  }
  // A failed or finalized block must be published before ANY new mutation,
  // including deletes. Only the capacity threshold may be skipped on delete.
  const bool pending =
      memory_store_ && (memory_store_->failed() || memory_store_->finalized());
  if (pending ||
      (doc.get_operator() != Operator::DELETE && ready_for_dump_block())) {
    auto s = flush_unsafe();
    CHECK_RETURN_STATUS(s);
  }

  // An automatic flush above may have consumed the last ID. Before logging
  // a row, ensure replay can create the vector writers and publication can
  // rotate the forward block. The exclusive segment lock keeps this budget
  // stable. A delete alone needs neither kind of block.
  if (!memory_store_ && doc.get_operator() != Operator::DELETE) {
    auto next = block_id_allocator_->load();
    constexpr auto max_id = std::numeric_limits<BlockID>::max();
    if (next > max_id - 2 * kMaxVectorFieldSize) {
      for (const auto &field : collection_schema_->vector_fields()) {
        const auto *params = dynamic_cast<const VectorIndexParams *>(
            field->index_params().get());
        if (!params)
          return Status::InternalError("Missing vector index parameters");
        next += NeedsQuantizedWriter(params->quantize_type()) ? 2 : 1;
      }
      if (next > max_id) return ResourceExhausted();
    }
  }

  std::vector<uint8_t> buf;
  try {
    buf = doc.serialize();
  } catch (const std::length_error &) {
    return Status::InvalidArgument("Document exceeds WAL length limit");
  } catch (const std::bad_alloc &) {
    return ResourceExhausted();
  }
  if (buf.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::InvalidArgument("Document exceeds WAL length limit");
  }

  if (!wal_file_) {
    if (retired_wal_) {
      auto s = remove_retired_wal();
      CHECK_RETURN_STATUS(s);
    }
    const auto &block = segment_meta_->writing_forward_block().value();
    const auto path = FileHelper::MakeWalPath(path_, id(), block.id_);
    WalOptions options;
    options.create_new = true;
    options.sync_interval_ms = options_.wal_sync_interval_ms_;
    if (WalFile::CreateAndOpen(path, options, &wal_file_) != 0) {
      return Status::InternalError("Failed to create WAL: ", path);
    }
  }

  const std::string_view payload(reinterpret_cast<const char *>(buf.data()),
                                 buf.size());
  if (wal_file_->append(payload) != 0) {
    return Status::InternalError("Failed to append WAL: segment[", id(),
                                 "], pk[", doc.pk_ref(), "], operator[",
                                 static_cast<int>(doc.get_operator()), "]");
  }
  return Status::OK();
}

Status SegmentImpl::finish_memory_components(
    const WritingSegmentDelta &delta, bool reopen_for_serving,
    const std::function<Status()> &publish) {
  const auto &block = *segment_meta_->writing_forward_block();
  segment_detail::VectorAppendPlan vectors;
  segment_detail::BlockIndexAppendPlan index;
  if (reopen_for_serving) {
    auto indexed = index.prepare(persist_block_metas_, persist_block_offsets_,
                                 delta.appended_blocks);
    CHECK_RETURN_STATUS(indexed);
    auto reserved = segment_detail::ReserveForAppend(persist_stores_);
    CHECK_RETURN_STATUS(reserved);
    auto prepared =
        vectors.prepare(vector_indexers_, memory_vector_indexers_,
                        quant_vector_indexers_, quant_memory_vector_indexers_);
    CHECK_RETURN_STATUS(prepared);
  }

  // Keep the live batches until both the persisted file readability check and
  // the manifest publish succeed. The manifest also selects this flush's
  // deletion snapshot.
  auto status = memory_store_->finalize();
  CHECK_RETURN_STATUS(status);
  const auto path = FileHelper::MakeForwardBlockPath(path_, id(), block.id_,
                                                     !options_.enable_mmap_);
  BaseForwardStore::Ptr persist_store;
  if (options_.enable_mmap_) {
    persist_store = std::make_shared<MmapForwardStore>(path);
  } else {
    persist_store = std::make_shared<BufferPoolForwardStore>(path);
  }
  status = persist_store->open();
  CHECK_RETURN_STATUS(status);
  if (!reopen_for_serving) {
    persist_store.reset();
  }
  status = publish();
  CHECK_RETURN_STATUS(status);

  memory_store_.reset();
  if (!reopen_for_serving) return Status::OK();
  persist_stores_.push_back(std::move(persist_store));
  index.commit();
  vectors.commit();
  memory_vector_indexers_.clear();
  quant_memory_vector_indexers_.clear();
  memory_vector_block_ids_.clear();
  quant_memory_vector_block_ids_.clear();
  return Status::OK();
}

Result<BlockID> SegmentImpl::allocate_block_id() {
  auto next = block_id_allocator_->load();
  while (next <= std::numeric_limits<BlockID>::max()) {
    if (block_id_allocator_->compare_exchange_weak(next, next + 1)) {
      return static_cast<BlockID>(next);
    }
  }
  return tl::make_unexpected(ResourceExhausted());
}

Status SegmentImpl::get_global_doc_ids(std::vector<int64_t> &doc_ids) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  const size_t n = doc_ids_->size();
  for (auto &doc_id : doc_ids) {
    if (doc_id == -1) continue;
    if (doc_id < 0 || static_cast<size_t>(doc_id) >= n) {
      return Status::InvalidArgument("segment_doc_id out of range: ", doc_id);
    }
    doc_id = static_cast<int64_t>((*doc_ids_)[doc_id]);
  }
  return Status::OK();
}


Result<uint64_t> SegmentImpl::get_global_doc_id(uint32_t segment_doc_id) const {
  // Read-only lookup into doc_ids_->
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  if (segment_doc_id >= doc_ids_->size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("segment_doc_id out of range"));
  }
  return (*doc_ids_)[segment_doc_id];
}


////////////////////////////////////////////////////////////////////////////////////
// Segment factory methods implementation
////////////////////////////////////////////////////////////////////////////////////

Result<Segment::Ptr> Segment::CreateAndOpen(
    const std::string &path, const CollectionSchema &schema,
    SegmentID segment_id, uint64_t min_doc_id, const IDMap::Ptr &id_map,
    const DeleteStore::Ptr &delete_store,
    const VersionManager::Ptr &version_manager, const SegmentOptions &options,
    WriterMode mode) try {
  auto segment = std::shared_ptr<SegmentImpl>(
      new SegmentImpl(path, schema, SegmentMeta(segment_id), id_map,
                      delete_store, version_manager));

  auto s = segment->create(options, min_doc_id, mode);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return segment;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

void Segment::SuppressCloseFlush(const Ptr &segment) noexcept {
  if (segment) static_cast<SegmentImpl &>(*segment).suppress_close_flush();
}

Status Segment::FlushForClose(const Ptr &segment) {
  return static_cast<SegmentImpl &>(*segment).flush_for_close();
}

Segment::Ptr Segment::PrepareSealed(const Ptr &source,
                                    const SegmentMeta &meta) {
  return static_cast<const SegmentImpl &>(*source).prepare_sealed(meta);
}

Segment::Ptr Segment::PrepareVectorReload(
    const VectorIndexTask &task, const CollectionSchema &schema,
    std::vector<VectorColumnIndexer::Ptr> &retired) {
  return static_cast<const SegmentImpl &>(*task.input_segment_)
      .prepare_vector_reload(task, schema, retired);
}

Result<Segment::Ptr> Segment::StageColumnChange(
    const Ptr &source, const CollectionSchema &target) {
  return static_cast<const SegmentImpl &>(*source).stage_column_change(target);
}

Status Segment::PrepareColumnCommit(const Ptr &staged) {
  return static_cast<SegmentImpl &>(*staged).prepare_column_commit();
}

void Segment::CommitColumnChange(const Ptr &staged) noexcept {
  static_cast<SegmentImpl &>(*staged).commit_column_change();
}

Result<Segment::Ptr> Segment::Open(const std::string &path,
                                   const CollectionSchema &schema,
                                   const SegmentMeta &segment_meta,
                                   const IDMap::Ptr &id_map,
                                   const DeleteStore::Ptr &delete_store,
                                   const VersionManager::Ptr &version_manager,
                                   const SegmentOptions &options) {
  auto segment = std::shared_ptr<SegmentImpl>(new SegmentImpl(
      path, schema, segment_meta, id_map, delete_store, version_manager));

  auto segment_path = FileHelper::MakeSegmentPath(path, segment_meta.id());
  // check path
  if (!FileHelper::DirectoryExists(segment_path)) {
    return tl::make_unexpected(Status::InternalError(
        "Segment open failed: segment path not found [", segment_path, "]"));
  }

  auto s = segment->Open(options);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return segment;
}

////////////////////////////////////////////////////////////////////////////////////
// FTS integration (delegated to FtsIndexer)
////////////////////////////////////////////////////////////////////////////////////

Status SegmentImpl::open_fts_indexers(bool create) {
  if (!collection_schema_->has_fts_field()) {
    return Status::OK();
  }

  if (create) {
    auto allocated_block_id = allocate_block_id();
    if (!allocated_block_id) return allocated_block_id.error();
    auto block_id = *allocated_block_id;
    auto fts_path = FileHelper::MakeFtsIndexPath(seg_path_, block_id);
    fts_indexer_ = FtsIndexer::CreateAndOpen(
        fts_path, collection_schema_->fts_fields(), true);
    if (!fts_indexer_) {
      return Status::InternalError("open_fts_indexers: create failed at [",
                                   fts_path, "]");
    }
    segment_meta_->add_persisted_block(
        BlockMeta{block_id, BlockType::FTS_INDEX, 0, 0, 0, {}});
  } else {
    for (const auto &block : segment_meta_->persisted_blocks()) {
      if (block.type() == BlockType::FTS_INDEX) {
        auto fts_path = FileHelper::MakeFtsIndexPath(seg_path_, block.id());
        fts_indexer_ = FtsIndexer::CreateAndOpen(
            fts_path, collection_schema_->fts_fields(), false,
            options_.read_only_);
        if (!fts_indexer_) {
          return Status::InternalError("open_fts_indexers: open failed at [",
                                       fts_path, "]");
        }
        break;
      }
    }
  }

  has_fts_ = (fts_indexer_ != nullptr);
  return Status::OK();
}

Status SegmentImpl::flush_fts_indexers() {
  if (!fts_indexer_) {
    return Status::OK();
  }
  return fts_indexer_->flush();
}

Status SegmentImpl::close_fts_indexers() {
  if (fts_indexer_) {
    fts_indexer_.reset();
  }
  return Status::OK();
}

Status SegmentImpl::insert_fts_indexer(Doc &doc) {
  if (!has_fts_) {
    return Status::OK();
  }
  for (const auto &field : collection_schema_->fts_fields()) {
    auto value = doc.get<std::string>(field->name());
    if (value.has_value()) {
      auto segment_doc_id = doc_ids_->size();
      auto s =
          fts_indexer_->insert(field->name(), segment_doc_id, value.value());
      if (!s.ok()) {
        return s;
      }
    }
  }
  return Status::OK();
}

Status SegmentImpl::dump_fts_indexers() {
  if (!has_fts_ || !fts_indexer_) {
    return Status::OK();
  }
  return fts_indexer_->seal_all();
}

fts::FtsColumnIndexerPtr SegmentImpl::get_fts_indexer(
    const std::string &field_name) const {
  if (!fts_indexer_) {
    return nullptr;
  }
  return fts_indexer_->get(field_name);
}

Result<std::vector<fts::FtsResult>> SegmentImpl::fts_search(
    const std::string &field_name, const fts::FtsAstNode &ast,
    const fts::FtsQueryParams &params) {
  auto indexer = get_fts_indexer(field_name);
  if (!indexer) {
    return tl::make_unexpected(
        Status::NotFound("FTS indexer not found: ", field_name));
  }

  auto ret = indexer->search(ast, params);
  if (!ret.has_value()) {
    return tl::make_unexpected(Status::InternalError(
        "FTS search failed: ", field_name, " ", ret.error().message()));
  }

  return std::move(ret.value());
}

Status SegmentImpl::create_fts_index(const std::string &column,
                                     const IndexParams::Ptr &index_params,
                                     SegmentMeta::Ptr *out_segment_meta,
                                     FtsIndexer::Ptr *out_fts_indexer,
                                     segment_detail::IndexStage &stage) {
  auto fts_params = std::dynamic_pointer_cast<FtsIndexParams>(index_params);
  if (!fts_params) {
    return Status::InvalidArgument("create_fts_index: not FtsIndexParams");
  }

  auto field = collection_schema_->get_field(column);
  if (!field) {
    return Status::NotFound("create_fts_index: field not found: ", column);
  }

  if (field->index_params() != nullptr) {
    if (*field->index_params() == *index_params) {
      // Already indexed with same params, nothing to do.
      *out_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
      *out_fts_indexer = fts_indexer_;
      return Status::OK();
    }
    if (field->index_params()->type() != index_params->type()) {
      return Status::InvalidArgument(
          "create_fts_index: field[", column, "] already has index type ",
          IndexTypeCodeBook::AsString(field->index_params()->type()));
    }
    // Same type but different params — will rebuild below.
  }

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_fts_index_block();

  segment_detail::IndexStage pending;
  auto reserved = reserve_ddl_block(BlockType::FTS_INDEX, pending.path);
  if (!reserved) return reserved.error();
  const auto block_id = *reserved;
  const auto &new_fts_path = pending.path;

  // Build a new schema that includes the new FTS field for the snapshot open.
  auto new_schema = std::make_shared<CollectionSchema>(*collection_schema_);
  new_schema->get_field(column)->set_index_params(index_params);

  FtsIndexer::Ptr new_fts_indexer;
  if (fts_indexer_) {
    // Snapshot existing fts DB, then open the copy with current schema.
    auto s = fts_indexer_->create_snapshot(new_fts_path);
    CHECK_RETURN_STATUS(s);

    new_fts_indexer = FtsIndexer::CreateAndOpen(
        new_fts_path, collection_schema_->fts_fields(), false);
  } else {
    // No existing fts DB — create a fresh one.
    new_fts_indexer =
        FtsIndexer::CreateAndOpen(new_fts_path, new_schema->fts_fields(), true);
  }
  if (!new_fts_indexer) {
    return Status::InternalError("create_fts_index: failed to open snapshot");
  }

  // If the field already exists in the snapshot (params change), remove it
  // first so we can recreate with the new params.
  if (new_fts_indexer->has_field(column)) {
    auto s = new_fts_indexer->remove_field_indexer(column);
    if (!s.ok()) {
      return s;
    }
  }

  {
    auto new_field_schema = std::make_shared<FieldSchema>(
        column, field->data_type(), field->nullable(), index_params);
    auto s = new_fts_indexer->create_field_indexer(*new_field_schema);
    if (!s.ok()) {
      return s;
    }
  }

  // Scan forward store and replay all existing documents.
  auto reader = scan({column});
  if (reader) {
    uint32_t seg_doc_id = 0;
    while (true) {
      auto batch = reader->Next();
      if (!batch.ok()) {
        return Status::InternalError("create_fts_index: scan failed: ",
                                     batch.status().message());
      }
      auto batch_value = batch.ValueOrDie();
      if (!batch_value) {
        break;
      }
      auto col_idx = batch_value->schema()->GetFieldIndex(column);
      if (col_idx < 0) {
        seg_doc_id += batch_value->num_rows();
        continue;
      }
      auto string_array = std::static_pointer_cast<arrow::StringArray>(
          batch_value->column(col_idx));
      for (int64_t i = 0; i < string_array->length(); ++i) {
        if (!string_array->IsNull(i)) {
          auto s = new_fts_indexer->insert(column, seg_doc_id,
                                           string_array->GetString(i));
          if (!s.ok()) {
            return s;
          }
        }
        seg_doc_id++;
      }
    }
  }

  // Seal the new field (flush + convert to BitPacked + drop side CFs).
  auto s = new_fts_indexer->seal(column);
  if (!s.ok()) {
    return s;
  }

  s = new_fts_indexer->flush();
  if (!s.ok()) {
    return s;
  }

  // Register the new block in segment meta.
  BlockMeta block;
  block.set_id(block_id);
  block.set_type(BlockType::FTS_INDEX);
  new_segment_meta->add_persisted_block(block);

  *out_segment_meta = new_segment_meta;
  *out_fts_indexer = std::move(new_fts_indexer);
  stage.path.swap(pending.path);

  return Status::OK();
}

Status SegmentImpl::drop_fts_index(const std::string &column,
                                   SegmentMeta::Ptr *out_segment_meta,
                                   FtsIndexer::Ptr *out_fts_indexer,
                                   segment_detail::IndexStage &stage) {
  auto field = collection_schema_->get_field(column);
  if (!field) {
    return Status::NotFound("drop_fts_index: field not found: ", column);
  }

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_fts_index_block();

  // Build a new schema without the FTS index on this column.
  auto new_schema = std::make_shared<CollectionSchema>(*collection_schema_);
  new_schema->get_field(column)->set_index_params(nullptr);

  if (!fts_indexer_) {
    *out_segment_meta = new_segment_meta;
    *out_fts_indexer = nullptr;
    return Status::OK();
  }

  // Check if other FTS fields remain after removal.
  bool has_other_fts = new_schema->has_fts_field();

  if (has_other_fts) {
    segment_detail::IndexStage pending;
    auto reserved = reserve_ddl_block(BlockType::FTS_INDEX, pending.path);
    if (!reserved) return reserved.error();
    const auto block_id = *reserved;
    const auto &new_fts_path = pending.path;

    // Snapshot and reopen without this field.
    auto s = fts_indexer_->create_snapshot(new_fts_path);
    CHECK_RETURN_STATUS(s);

    auto new_fts_indexer = FtsIndexer::CreateAndOpen(
        new_fts_path, collection_schema_->fts_fields(), false);
    if (!new_fts_indexer) {
      return Status::InternalError("drop_fts_index: failed to open snapshot");
    }

    s = new_fts_indexer->remove_field_indexer(column);
    CHECK_RETURN_STATUS(s);

    s = new_fts_indexer->flush();
    CHECK_RETURN_STATUS(s);

    BlockMeta block;
    block.set_id(block_id);
    block.set_type(BlockType::FTS_INDEX);
    new_segment_meta->add_persisted_block(block);

    *out_fts_indexer = std::move(new_fts_indexer);
    stage.path.swap(pending.path);
  } else {
    // Last FTS field removed — no new indexer.
    *out_fts_indexer = nullptr;
  }

  *out_segment_meta = new_segment_meta;
  return Status::OK();
}

Status SegmentImpl::reload_fts_index(const CollectionSchema &schema,
                                     const SegmentMeta::Ptr &segment_meta,
                                     const FtsIndexer::Ptr &new_fts_indexer) {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  collection_schema_ = std::make_shared<CollectionSchema>(schema);
  invalidate_fetch_projection();
  segment_meta_ = segment_meta;
  fresh_persist_block_offset();
  // Never aborts the reload: the indexer below must still be installed.
  publish_persisted_read_state();

  if (fts_indexer_) {
    auto old_dir = fts_indexer_->working_dir();
    fts_indexer_ = new_fts_indexer;
    FileHelper::RemoveDirectory(old_dir);
  } else {
    fts_indexer_ = new_fts_indexer;
  }

  has_fts_ = (fts_indexer_ != nullptr);

  return Status::OK();
}

}  // namespace zvec
