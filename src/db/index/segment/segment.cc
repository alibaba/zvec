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
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <ailego/parallel/multi_thread_list.h>
#include <ailego/pattern/defer.h>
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
#include "db/common/typedef.h"
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_indexer.h"
#include "db/index/column/fts_column/fts_mutable_snapshot.h"
#include "db/index/column/fts_column/fts_temp_directory.h"
#include "db/index/column/fts_column/fts_writing_index.h"
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/column/vector_column/vector_column_indexer.h"
#include "db/index/column/vector_column/vector_column_params.h"
#include "db/index/common/doc_field_converter.h"
#include "db/index/common/index_filter.h"
#include "db/index/common/meta.h"
#include "db/index/common/scalar_index_directory.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/storage/base_forward_store.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/memory_forward_store.h"
#include "db/index/storage/mmap_forward_store.h"
#include "db/index/storage/parquet_memory_pool.h"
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

  Result<PreparedFtsSeal> prepare_fts_seal(
      const DurableFile::Hook &hook) override;
  void publish_fts_seal(PreparedFtsSeal prepared) override;
  Status checkpoint_for_fts(const DurableFile::Hook &hook = {}) override;
  Status drain_fts_before_switch(PublicationLock &publication) override;
  Result<PreparedColumnCopy> prepare_column_change(
      SegmentID target,
      const std::function<Status(Segment *)> &change) override;

  class SegmentIndexFilter : public IndexFilter {
   public:
    SegmentIndexFilter(const DeleteStore::Ptr &delete_store,
                       SegmentImpl::Ptr impl)
        : delete_store_(delete_store), impl_(impl) {}

    bool is_filtered(uint64_t id) const override;
    bool has_fast_batch_filter() const override {
      return true;
    }
    void is_filtered_batch(const uint64_t *ids, size_t count,
                           uint8_t *out_filtered) const override;
    bool collect_unfiltered_offsets_bounded(
        uint64_t base_row, size_t count, size_t max_live,
        std::vector<uint32_t> *out_offsets) const override;

   private:
    DeleteStore::Ptr delete_store_;
    std::weak_ptr<SegmentImpl> impl_;
  };

  SegmentImpl(const std::string &path, const CollectionSchema &schema,
              const SegmentMeta &segment_meta, const IDMap::Ptr &id_map,
              const DeleteStore::Ptr &delete_store,
              const VersionManager::Ptr &version_manager)
      : path_(path),
        collection_schema_(std::make_shared<CollectionSchema>(schema)),
        segment_meta_(std::make_shared<SegmentMeta>(segment_meta)),
        version_manager_(version_manager),
        id_map_(id_map),
        delete_store_(delete_store) {
    seg_path_ = FileHelper::MakeSegmentPath(path_, segment_meta.id());
    if (version_manager_) {
      directory_owner_ =
          version_manager_->fts_retirement()->track(seg_path_, true, false);
    }
  }

  virtual ~SegmentImpl() {
    try {
      auto s = close();
      if (!s.ok()) {
        LOG_ERROR("Failed to close segment[%d] during destruction: %s", id(),
                  s.message().c_str());
      }
    } catch (...) {
    }
    if (need_destroyed_) {
      try {
        auto s = cleanup();
        if (!s.ok()) {
          LOG_WARN(
              "Cleanup of retired segment[%d] failed during destruction: "
              "%s; the directory will be left for cleanup on a future "
              "read-write open",
              id(), s.message().c_str());
        }
      } catch (...) {
      }
    }
  }

  SegmentID id() const override;

  void doc_id_range(uint64_t *min_id, uint64_t *max_id) const override;

  uint64_t doc_count_snapshot() const override;

  SegmentMeta::Ptr meta() const override;

  uint64_t doc_count(const IndexFilter::Ptr filter = nullptr) override;

  Status check_compaction_doc_ids() const override {
    return doc_id_count_status_;
  }

  bool has_record() override;

  void set_initial_doc_id(uint64_t min_doc_id) override;

  bool requires_writer_switch() const override {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    return requires_writer_switch_unsafe();
  }

  bool is_frozen() const override {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    return frozen_;
  }

  Status insert(Doc &doc, PublicationLock *publication) override;

  Status update(Doc &doc, uint64_t previous_id,
                PublicationLock *publication) override;

  Status upsert(Doc &doc, PublicationLock *publication) override;

  Status Delete(const std::string &pk) override;

  Status Delete(uint64_t g_doc_id) override;

  Doc::Ptr fetch(uint64_t g_doc_id,
                 const std::optional<std::vector<std::string>> &output_fields =
                     std::nullopt,
                 bool include_vector = true) override;

  Result<Doc::Ptr> fetch_doc_result(
      uint64_t g_doc_id,
      const std::optional<std::vector<std::string>> &output_fields =
          std::nullopt,
      bool include_vector = true) override;

  DocPtrList fetch_batch(
      const std::vector<uint64_t> &doc_ids,
      const std::optional<std::vector<std::string>> &output_fields,
      bool include_vector) override;

  Result<DocPtrList> fetch_batch_result(
      const std::vector<uint64_t> &doc_ids,
      const std::optional<std::vector<std::string>> &output_fields,
      bool include_vector) override;

  bool populate_doc_vectors_unsafe(int segment_doc_id, uint64_t g_doc_id,
                                   Doc *doc) const;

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

  const IndexFilter::Ptr get_filter(bool stable_rows) override;

  Status create_all_vector_indexes(
      int concurrency, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *quant_vector_indexers,
      UnpublishedArtifactGuard *unpublished_artifacts,
      std::atomic<bool> *stop_flag) override;

  Status create_vector_index(
      const std::string &column, const IndexParams::Ptr &index_params,
      int concurrency, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *quant_vector_indexers,
      UnpublishedArtifactGuard *unpublished_artifacts,
      std::atomic<bool> *stop_flag) override;

  Status drop_vector_index(
      const std::string &column, SegmentMeta::Ptr *new_segment_meta,
      std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          *vector_indexers,
      fts::FtsFileOwner::Pointer *candidate,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) override;

  Status reload_vector_index(
      const CollectionSchema &schema, const SegmentMeta::Ptr &new_segment_meta,
      const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          &vector_indexers,
      const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
          &quant_vector_indexers) override;

  Result<std::vector<fts::FtsFileOwner::Pointer>> prepare_index_retirement(
      const SegmentMeta &replacement) override;

  bool vector_index_ready(const std::string &column,
                          const IndexParams::Ptr &index_params) const override;

  bool all_vector_index_ready() const override;

  Status create_scalar_index(
      const std::vector<std::string> &columns,
      const IndexParams::Ptr &index_params, SegmentMeta::Ptr *new_segment_meta,
      InvertedIndexer::Ptr *new_scalar_indexer,
      fts::FtsFileOwner::Pointer *candidate,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) override;

  Status drop_scalar_index(
      const std::vector<std::string> &columns,
      SegmentMeta::Ptr *new_segment_meta,
      InvertedIndexer::Ptr *new_scalar_indexer,
      fts::FtsFileOwner::Pointer *candidate,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) override;

  Status reload_scalar_index(
      const CollectionSchema &schema, const SegmentMeta::Ptr &segment_meta,
      const InvertedIndexer::Ptr &scalar_indexer) override;

  Status create_fts_index(
      const std::string &column, const IndexParams::Ptr &index_params,
      bool use_run_writer, SegmentMeta::Ptr *new_segment_meta,
      FtsIndexer::Ptr *output_fts_indexer,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) override;

  Status drop_fts_index(
      const std::string &column, SegmentMeta::Ptr *new_segment_meta,
      FtsIndexer::Ptr *output_fts_indexer,
      UnpublishedArtifactGuard *unpublished_artifacts = nullptr) override;

  Status reload_fts_index(const CollectionSchema &schema,
                          const SegmentMeta::Ptr &segment_meta,
                          const FtsIndexer::Ptr &new_fts_indexer) override;

  Result<fts::FtsFieldSource::Ptr> open_fts_source(
      const std::string &field_name,
      const std::shared_ptr<fts::FtsSpoolWorkspace> &workspace) const override;

  Result<PreparedFtsSeal> prepare_fts_rewrite(
      const DurableFile::Hook &hook,
      const std::atomic<bool> *stop_flag) override;

  void publish_fts_index(CollectionSchema::Ptr schema,
                         PreparedFtsSeal prepared) override;

  Status dump(DumpMode mode) override;

  Result<ReuseDecision> prepare_for_reuse(
      std::atomic<bool> *stop_flag) override;

  void remove_writing_forward_block() override;

  Status flush() override;
  Status sync_wal() override;

  Status destroy() override;

  arrow::Result<TablePtr> fetch(
      const std::vector<std::string> &columns,
      const std::vector<int> &segment_doc_ids) const override;

  arrow::Result<ExecBatchPtr> fetch(const std::vector<std::string> &columns,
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

  Status check_add_column_block_id_headroom(
      const FieldSchema::Ptr &column_schema) const override;

  Status check_alter_column_block_id_headroom(
      const std::string &column_name,
      const FieldSchema::Ptr &new_column_schema) const override;

  Status add_column(FieldSchema::Ptr column_schema,
                    const std::string &expression,
                    const AddColumnOptions &options,
                    PreparedColumnChange *prepared) override;

  Status alter_column(const std::string &column_name,
                      const FieldSchema::Ptr &new_column_schema,
                      const AlterColumnOptions &options,
                      PreparedColumnChange *prepared) override;

  Status drop_column(const std::string &column_name,
                     PreparedColumnChange *prepared) override;

 public:
  Status Open(const SegmentOptions &options, const WalReplayHooks &hooks = {});
  Status create(const SegmentOptions &options, uint64_t min_doc_id,
                bool first_fts);

 private:
  Status close(bool retiring = false);
  // Caller holds seg_mtx_ exclusively (insert, dump, close, or public flush).
  Status flush_unsafe();
  void install_fts_index_unsafe(FtsIndexer::Ptr indexer);
  Result<PreparedFtsSeal> prepare_fts_fields(
      const CollectionSchema &schema, const std::string &rebuild_column = {},
      bool use_run_writer = false);
  Result<fts::format::FieldMetadata> build_fts_field(
      const FieldSchema::Ptr &field, uint32_t rows,
      fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
      uint32_t ordinal, uint64_t temporary_bytes, bool use_run_writer);
  Status cleanup();
  bool ready_for_dump_block();
  bool requires_writer_switch_unsafe() const {
    return frozen_ ||
           (invert_indexers_ && invert_indexers_->has_sealed_column()) ||
           (fts_indexer_ && fts_indexer_->has_sealed_field());
  }

  // Helper functions for Open()
  Status load_persist_scalar_blocks();
  Status load_scalar_index_blocks(bool create = false);
  Status load_vector_index_blocks();
  Status init_memory_components();
  Status finish_memory_components(
      BaseForwardStore::Ptr persist_store,
      const std::optional<BlockMeta> &next_writing_block);

  using PersistBlockOffsetsArray = std::array<
      std::variant<std::vector<int>,
                   std::unordered_map<std::string, std::vector<int>>>,
      static_cast<size_t>(BlockType::VECTOR_INDEX_QUANTIZE) + 1>;
  using PersistBlockMetasArray = std::array<
      std::variant<std::vector<BlockMeta>,
                   std::unordered_map<std::string, std::vector<BlockMeta>>>,
      static_cast<size_t>(BlockType::VECTOR_INDEX_QUANTIZE) + 1>;

  struct PersistBlockState {
    PersistBlockOffsetsArray offsets;
    PersistBlockMetasArray metas;
  };

  struct PendingColumn {
    // Declared first so handles (next_persist_stores, next_indexer) are
    // destroyed and closed before unpublished_artifacts removes files/dirs.
    UnpublishedArtifactGuard unpublished_artifacts;
    SegmentMeta::Ptr next_meta;
    CollectionSchema::Ptr next_schema;
    std::vector<BaseForwardStore::Ptr> next_persist_stores;
    std::unique_ptr<PersistBlockState> next_block_state;
    bool replace_indexer = false;
    InvertedIndexer::Ptr next_indexer;
    std::vector<std::string> retired_files;
    std::vector<std::string> retired_dirs;
  };
  static std::unique_ptr<PersistBlockState> build_persist_block_state(
      const SegmentMeta &meta);
  Status prepare_column_change(
      const std::string &old_column_name, const FieldSchema *old_field_schema,
      const FieldSchema::Ptr &new_column_schema,
      const std::shared_ptr<arrow::ChunkedArray> &new_column,
      const std::vector<BlockMeta> &new_blocks, PendingColumn &pending);
  void publish_prepared_column(PendingColumn &pending) noexcept;
  void rebuild_prepared_read_state() noexcept;
  static void release_prepared_column_handles(PendingColumn &pending) noexcept;
  static void retire_prepared_column(PendingColumn &pending) noexcept;
  Status finish_column_change(const std::shared_ptr<PendingColumn> &pending,
                              PreparedColumnChange *prepared);

  void fresh_persist_block_offset(bool appended_blocks = false);
  static void calculate_block_offsets(PersistBlockOffsetsArray &offsets,
                                      const PersistBlockMetasArray &metas);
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

  Status prepare_scalar_seal(PreparedFtsSeal *prepared);
  Result<ScalarIndexDirectory> allocate_scalar_directory(
      BlockMeta *block, fts::FtsFileOwner::Pointer *candidate);
  struct ReservedBlockIds {
    uint64_t next;
    uint64_t end;
  };
  Result<std::pair<BlockID, std::string>> allocate_index_path(
      const std::function<std::string(BlockID)> &make_path,
      ReservedBlockIds *reserved = nullptr);
  Result<std::pair<BlockID, std::string>> allocate_vector_index_path(
      const std::string &column, bool quantized,
      ReservedBlockIds *reserved = nullptr);
  Result<VectorColumnIndexer::Ptr> merge_vector_indexer(
      const std::string &index_file_path, const FieldSchema &field,
      const std::vector<VectorColumnIndexer::Ptr> &source_indexers,
      int concurrency, std::atomic<bool> *stop_flag);

  // Helper functions for Insert/Update/Upsert/Delete
  template <typename ValueType>
  Status insert_scalar(InvertedColumnIndexer::Ptr &indexer, const Doc &doc,
                       const FieldSchema::Ptr &field);
  template <typename ValueType>
  Status insert_vector(VectorColumnIndexer::Ptr &indexer, const Doc &doc,
                       const FieldSchema::Ptr &field);

  Status insert_scalar_indexer(Doc &doc);
  Status insert_fts_indexer(Doc &doc);
  Status prepare_fts_document(Doc &doc);
  Status migrate_fts_writer(std::atomic<bool> *stop_flag,
                            bool *publishing) override;
  Status copy_checkpoint(const std::string &destination) override;
  void publish_fts_checkpoint();
  void preserve_fts_checkpoint();
  Status insert_vector_indexer(Doc &doc);
  Status internal_insert(Doc &doc, uint64_t previous_id = INVALID_DOC_ID,
                         const FtsIndexer::PreparedWrite *legacy = nullptr);
  Status internal_update(Doc &doc);
  Result<Doc::Ptr> read_wal_document(WalFile &wal, uint64_t *next_doc_id,
                                     size_t sequence, size_t row) const;
  Status remove_retired_wal();
  Status internal_delete(const Doc &doc);
  Status prepare_append(Doc &doc, bool replay,
                        std::unique_lock<std::shared_mutex> *segment = nullptr,
                        PublicationLock *collection = nullptr);
  Status apply_logged(Doc &doc,
                      std::unique_lock<std::shared_mutex> *segment = nullptr,
                      PublicationLock *collection = nullptr);

  Status recover(const WalReplayHooks &hooks);
  Status open_wal_file();
  Status check_writable() const;
  Status append_wal(const Doc &doc, std::string_view payload);
  Status update_version(uint32_t delete_snapshot_path_suffix,
                        std::optional<FtsWritingDescriptor> next_checkpoint);
  Status flush_checkpoint_indexes();
  Status flush_checkpoint(bool durable, const DurableFile::Hook &hook = {});
  Status sync_checkpoint(uint32_t delete_suffix = UINT32_MAX,
                         bool immutable = false,
                         const DurableFile::Hook &hook = {});

  Result<uint64_t> get_global_doc_id(uint32_t segment_doc_id) const;

  Result<BlockID> try_allocate_block_id();
  Result<BlockID> try_allocate_block_ids(size_t count);
  size_t count_writing_vector_block_ids() const;
  size_t needed_writing_lifecycle_block_ids() const;
  bool has_block_id_headroom(size_t count) const;
  Status ensure_writing_block_id_headroom() const;
  Status scan_max_block_id_from_meta_and_disk(BlockID *out_max) const;
  Status reclaim_unpublished_vector_artifacts_for_recovery();

  bool validate(const std::vector<std::string> &columns) const;

  Result<DocPtrList> fetch_batch_mmap(
      const std::vector<uint64_t> &doc_ids,
      const std::optional<std::vector<std::string>> &output_fields);
  Result<DocPtrList> fetch_batch_buffered(
      const std::vector<uint64_t> &doc_ids,
      const std::optional<std::vector<std::string>> &output_fields);

  arrow::Result<Doc::Ptr> fetch_direct_doc_unsafe(
      const std::vector<std::string> &columns,
      const std::shared_ptr<arrow::Schema> &schema, int row) const;
  Result<Doc::Ptr> fetch_doc_locked(
      int segment_doc_id, uint64_t g_doc_id,
      const std::vector<std::string> &forward_columns,
      const std::shared_ptr<arrow::Schema> &result_schema,
      bool include_vector) const;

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


  // FTS helpers
  Status open_fts_indexers(bool create, bool first_fts = false);
  Status close_fts_indexers();
  Status flush_fts_indexers();
  static Status dump_fts_indexers(const FtsIndexer::Ptr &fts_indexer);

  Status insert_array_to_invert_indexer(
      const FieldSchema::Ptr &schema,
      const std::shared_ptr<arrow::ChunkedArray> &data,
      InvertedColumnIndexer::Ptr *column_indexer);

  // Require seg_mtx_; the public fetch() overloads take it before entering, so
  // a nested fetch never locks it twice.
  static arrow::Result<TablePtr> fetch_store_result(
      BaseForwardStore *store, const std::vector<std::string> &columns,
      const std::vector<int> &indices, bool allow_copy_oom_stream_retry) {
    if (!allow_copy_oom_stream_retry) {
      if (auto *buffered = dynamic_cast<BufferPoolForwardStore *>(store)) {
        return buffered->fetch_result(columns, indices, false);
      }
    }
    return store->fetch_result(columns, indices);
  }

  arrow::Result<TablePtr> fetch_unsafe(
      const std::vector<std::string> &columns,
      const std::vector<int> &segment_doc_ids,
      bool allow_copy_oom_stream_retry = true) const;
  arrow::Result<ExecBatchPtr> fetch_exec_unsafe(
      const std::vector<std::string> &columns, int segment_doc_id) const;
  arrow::Result<TablePtr> fetch_normal(
      const std::vector<std::string> &columns,
      const std::shared_ptr<arrow::Schema> &result_schema,
      const std::vector<int> &segment_doc_ids,
      bool allow_copy_oom_stream_retry = true) const;
  arrow::Result<TablePtr> fetch_shared_block(
      const std::vector<std::string> &columns,
      const std::shared_ptr<arrow::Schema> &result_schema,
      const std::vector<int> &segment_doc_ids,
      bool allow_copy_oom_stream_retry = true) const;

  // For performance tuning
  arrow::Result<TablePtr> fetch_perf(
      const std::vector<std::string> &columns,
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
  void publish_persisted_read_state() noexcept;

 private:
  // scalar forward (uses segment-local doc ID)
  fts::FtsFileOwner::Pointer directory_owner_;
  MemForwardStore::Ptr memory_store_;
  // A completed writer whose immutable replacement has not opened yet.
  // Retry the checkpoint before admitting another WAL record/write.
  bool finishing_memory_block_{false};
  // The writing path appends immutable forward/vector blocks. Reset the
  // prefix whenever metadata is rewritten; legacy opens start at zero.
  size_t synced_block_count_{0};
  std::vector<BaseForwardStore::Ptr> persist_stores_;

  // Destroy native handles before releasing these pins. Reopened segments
  // share pins for unchanged files across successive same-ID replacements.
  std::unordered_map<std::string, fts::FtsFileOwner::Pointer>
      index_file_owners_;
  // scalar index (uses segment-local doc ID)
  InvertedIndexer::Ptr invert_indexers_;

  // FTS index (uses segment-local doc ID)
  FtsIndexer::Ptr fts_indexer_;
  fts::FtsWritingIndex::Ptr writing_fts_;
  std::unique_ptr<fts::PreparedFtsDocument> prepared_fts_;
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

  std::string path_;
  std::string seg_path_;
  CollectionSchema::Ptr collection_schema_;
  mutable std::shared_ptr<const FetchProjection> default_fetch_projection_;
  SegmentMeta::Ptr segment_meta_;
  VersionManager::Ptr version_manager_;
  SegmentOptions options_;

  IDMap::Ptr id_map_;
  DeleteStore::Ptr delete_store_;

  // Leaf lock for doc_ids_ mutations and lock-free-of-seg_mtx_ point lookups
  // in get_global_doc_id(). Lock order: seg_mtx_ -> doc_ids_mtx_. Never hold
  // doc_ids_mtx_ while acquiring any other lock or awaiting FTS iterators.
  mutable std::shared_mutex doc_ids_mtx_;
  // Maps segment-local doc ID (array index) to global doc ID (stored value)
  std::vector<uint64_t> doc_ids_;

  // Set once during open, before the segment is published.
  Status doc_id_count_status_;

  // Only valid for a read-only collection; queries never modify this flag.
  bool has_identity_doc_ids_{false};

  std::unique_ptr<PersistBlockState> persist_block_state_ =
      std::make_unique<PersistBlockState>();

  std::atomic<uint64_t> doc_id_allocator_{0};
  // The next ID may be one past the largest on-disk BlockID.
  std::atomic<uint64_t> block_id_allocator_{0};
  // Reserved alongside writing vector block IDs so the flush/close that ends
  // this writing batch cannot fail due to block ID exhaustion.
  std::optional<BlockID> reserved_next_writing_block_id_;

  // WAL
  WalFilePtr wal_file_{nullptr};
  // Once the checkpoint is published, only removal may be retried.
  WalFilePtr retired_wal_{nullptr};
  uint64_t wal_sequence_{0};
  // Destruction is also used to release partially opened segments. Only a
  // fully initialized writer may checkpoint on close.
  bool checkpoint_on_close_{false};

  bool frozen_{false};
  bool freezing_{false};

  // Segment-level lock for mutable segment state: the forward stores, the
  // indexer maps, the column set, the block metadata, and freezing_/frozen_.
  // Write paths take it exclusive, read accessors shared. Public entries lock;
  // the *_unsafe helpers and the memory-component rebuild assume the caller
  // holds it.
  //
  // Lock order: seg_mtx_ -> doc_ids_mtx_. Mutations to doc_ids_ hold both
  // exclusive seg_mtx_ and exclusive doc_ids_mtx_, while get_global_doc_id()
  // takes only shared doc_ids_mtx_ (never seg_mtx_). dump() releases seg_mtx_
  // while sealing FTS indexers (with freezing_ == true blocking mutators) so
  // in-flight FTS filter callbacks can safely acquire shared seg_mtx_.
  // Note: doc_count() reads doc_ids_ without locking and relies on caller
  // synchronization (Collection::write_mtx_ or frozen-segment immutability).
  mutable std::shared_mutex seg_mtx_;

  static constexpr size_t INVALID_CHUNK_LAYOUT_ID =
      std::numeric_limits<size_t>::max();

  // Published as one snapshot. IPC projections and read-only batch fetch
  // share the same ChunkedArrays, including independently chunked DDL columns.
  struct PersistedReadState {
    struct Column {
      std::shared_ptr<arrow::ChunkedArray> data;
      arrow::Result<ForwardColumn::Ptr> forward{ForwardColumn::Ptr{}};
      size_t fetch_layout{INVALID_CHUNK_LAYOUT_ID};
    };

    int64_t num_rows{0};
    // Persisted IPC projections own their views. On a read-only segment
    // with a writing block, only batch fetch uses the state.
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
  bool need_destroyed_{false};

  // Inner classes
  class CombinedRecordBatchReader;
};

class SegmentImpl::CombinedRecordBatchReader : public arrow::RecordBatchReader {
 public:
  CombinedRecordBatchReader(
      std::vector<std::shared_ptr<arrow::RecordBatchReader>> readers,
      const std::vector<std::string> &columns,
      const std::shared_ptr<arrow::Schema> &target_schema);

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

namespace {
// Finish mapping a chunk (including releasing any mapping lock) before
// acquiring the delete bitmap lock. Unknown rows are never excluded.
template <typename MapRows>
void FilterDeletedRows(const DeleteStore *store, const uint64_t *ids,
                       size_t count, uint8_t *out, MapRows map_rows) {
  std::fill_n(out, count, 0);
  if (!store || store->empty()) {
    return;
  }
  constexpr size_t kChunk = 64;
  uint64_t global_ids[kChunk];
  uint8_t positions[kChunk], deleted[kChunk];
  for (size_t pos = 0; pos < count; pos += kChunk) {
    size_t valid = 0;
    map_rows(ids + pos, std::min(count - pos, kChunk),
             [&](size_t i, uint64_t global_id) {
               positions[valid] = i;
               global_ids[valid++] = global_id;
             });
    store->is_deleted_batch(global_ids, valid, deleted);
    for (size_t i = 0; i < valid; ++i) {
      out[pos + positions[i]] = deleted[i];
    }
  }
}
}  // namespace

void SegmentImpl::SegmentIndexFilter::is_filtered_batch(
    const uint64_t *ids, size_t count, uint8_t *out_filtered) const {
  auto impl = impl_.lock();
  FilterDeletedRows(
      impl ? delete_store_.get() : nullptr, ids, count, out_filtered,
      [&](const uint64_t *rows, size_t n, auto emit) {
        std::shared_lock<std::shared_mutex> lock(impl->doc_ids_mtx_);
        for (size_t i = 0; i < n; ++i) {
          // Match get_global_doc_id's local ID type.
          const auto row = static_cast<uint32_t>(rows[i]);
          if (row < impl->doc_ids_.size()) {
            emit(i, impl->doc_ids_[row]);
          }
        }
      });
}

bool SegmentImpl::SegmentIndexFilter::collect_unfiltered_offsets_bounded(
    uint64_t base_row, size_t count, size_t max_live,
    std::vector<uint32_t> *out_offsets) const {
  out_offsets->clear();
  auto impl = impl_.lock();
  if (!impl || !delete_store_ || delete_store_->empty()) {
    if (count > max_live) return false;
    out_offsets->resize(count);
    for (size_t i = 0; i < count; ++i) {
      (*out_offsets)[i] = static_cast<uint32_t>(i);
    }
    return true;
  }

  // Copy local->global doc IDs in small stack chunks under the leaf
  // `doc_ids_mtx_` lock (never nested with DeleteStore's lock), then test the
  // chunk via DeleteStore's batched lookup so lock hold time stays bounded and
  // no heap allocation happens while holding any lock.
  constexpr size_t kChunk = 256;
  uint64_t gids[kChunk];
  bool valid[kChunk];
  uint8_t deleted[kChunk];
  for (size_t pos = 0; pos < count; pos += kChunk) {
    const size_t n = std::min(kChunk, count - pos);
    size_t valid_count = 0;
    {
      std::shared_lock<std::shared_mutex> lock(impl->doc_ids_mtx_);
      const size_t total = impl->doc_ids_.size();
      for (size_t i = 0; i < n; ++i) {
        const uint64_t row = base_row + static_cast<uint64_t>(pos + i);
        if (row < total) {
          gids[valid_count++] = impl->doc_ids_[static_cast<size_t>(row)];
          valid[i] = true;
        } else {
          valid[i] = false;
        }
      }
    }
    if (valid_count > 0) {
      delete_store_->is_deleted_batch(gids, valid_count, deleted);
    }
    size_t v = 0;
    for (size_t i = 0; i < n; ++i) {
      const bool is_del = valid[i] ? (deleted[v++] != 0) : false;
      if (!is_del) {
        if (out_offsets->size() >= max_live) {
          return false;
        }
        out_offsets->push_back(static_cast<uint32_t>(pos + i));
      }
    }
  }
  return true;
}

Status SegmentImpl::Open(const SegmentOptions &options,
                         const WalReplayHooks &hooks) {
  options_ = options;
  options_.enable_mmap_ = version_manager_->enable_mmap();

  filter_ =
      std::make_shared<SegmentIndexFilter>(delete_store_, shared_from_this());

  // load persist forward blocks
  auto s = load_persist_scalar_blocks();
  CHECK_RETURN_STATUS(s);

  // load scalar indexes
  s = load_scalar_index_blocks();
  CHECK_RETURN_STATUS(s);

  // load FTS indexes
  s = open_fts_indexers(false);
  CHECK_RETURN_STATUS(s);

  // load vector indexes
  s = load_vector_index_blocks();
  CHECK_RETURN_STATUS(s);

  auto writing_block = segment_meta_->writing_forward_block();
  if (!writing_block.has_value() && !options_.read_only_) {
    return Status::InternalError(
        "No writing block found when in writing mode.");
  }

  // A persisted input stays frozen even if its indexes need rebuilding.
  frozen_ = !writing_block.has_value();
  if (writing_block.has_value()) {
    doc_id_allocator_ = writing_block.value().min_doc_id();
  }

  BlockID max_block_id{0};
  s = scan_max_block_id_from_meta_and_disk(&max_block_id);
  CHECK_RETURN_STATUS(s);
  block_id_allocator_.store(static_cast<uint64_t>(max_block_id) + 1ULL);

  if (writing_block.has_value()) {
    // recover writing block
    s = recover(hooks);
    CHECK_RETURN_STATUS(s);
  }

  fresh_persist_block_offset();

  // The read state is an optimization. Failing to prepare it must not make
  // the segment unopenable; queries use locked fetch instead.
  publish_persisted_read_state();

  // All persisted doc IDs must be loaded before checking identity.
  if (options_.read_only_) {
    has_identity_doc_ids_ = true;
    for (size_t i = 0; i < doc_ids_.size(); ++i) {
      if (doc_ids_[i] != i) {
        has_identity_doc_ids_ = false;
        break;
      }
    }
  }

  checkpoint_on_close_ = !options_.read_only_;
  return Status::OK();
}

Status SegmentImpl::create(const SegmentOptions &options, uint64_t min_doc_id,
                           bool first_fts) {
  options_ = options;
  filter_ =
      std::make_shared<SegmentIndexFilter>(delete_store_, shared_from_this());

  // init memory forward block
  auto block_id_res = try_allocate_block_id();
  if (!block_id_res.has_value()) {
    return block_id_res.error();
  }
  const BlockID block_id = block_id_res.value();
  std::vector<std::string> columns{GLOBAL_DOC_ID, USER_ID};
  std::vector<std::string> schema_forward_fields =
      collection_schema_->forward_field_names();
  columns.insert(columns.end(), schema_forward_fields.begin(),
                 schema_forward_fields.end());

  segment_meta_->set_writing_forward_block(
      {block_id, BlockType::SCALAR, 0, 0, 0, columns});
  set_initial_doc_id(min_doc_id);
  auto vector_fields = collection_schema_->vector_fields();
  for (auto &field : vector_fields) {
    if (field->index_params()->type() == IndexType::FLAT) {
      segment_meta_->add_indexed_vector_field(field->name());
    }
  }
  auto s = load_scalar_index_blocks(true);
  CHECK_RETURN_STATUS(s);

  s = open_fts_indexers(true, first_fts);
  CHECK_RETURN_STATUS(s);

  checkpoint_on_close_ = true;
  return Status::OK();
}

void SegmentImpl::set_initial_doc_id(uint64_t min_doc_id) {
  assert(!has_record());
  auto &block = segment_meta_->writing_forward_block().value();
  block.set_min_doc_id(min_doc_id);
  block.set_max_doc_id(min_doc_id);
  doc_id_allocator_.store(min_doc_id);
}

Status SegmentImpl::close(bool retiring) {
  // Exclusive: flush() below rewrites the stores readers read; destroy()
  // reaches here without the lock.
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  closed_ = true;
  persisted_read_state_.reset();
  Status result = Status::OK();
  if (checkpoint_on_close_ && !need_destroyed_ &&
      !(version_manager_ && version_manager_->requires_recovery())) {
    result = flush_unsafe();
  }
  checkpoint_on_close_ = false;
  // Closing RocksDB can flush partially built ranges after a cancelled seal.
  // Keep the frozen input's handle until the destructor calls close() outside
  // the collection locks, before cleanup removes the segment directory.
  if (!retiring || segment_meta_->has_writing_forward_block()) {
    invert_indexers_.reset();
  }
  close_fts_indexers();
  for (const auto &[name, indexers] : vector_indexers_) {
    for (auto indexer : indexers) {
      indexer->close();
    }
  }
  vector_indexers_.clear();
  for (const auto &[name, indexers] : quant_vector_indexers_) {
    for (auto indexer : indexers) {
      indexer->close();
    }
  }
  quant_vector_indexers_.clear();
  for (auto [name, indexer] : memory_vector_indexers_) {
    indexer->close();
  }
  memory_vector_indexers_.clear();
  for (auto [name, indexer] : quant_memory_vector_indexers_) {
    indexer->close();
  }
  quant_memory_vector_indexers_.clear();

  // Release forward stores and wal so their file handles/mappings are
  // dropped before cleanup() removes the segment directory (on Windows
  // open/mapped files cannot be deleted).
  persist_stores_.clear();
  memory_store_.reset();
  if (wal_file_) {
    wal_file_->close();
    wal_file_.reset();
  }

  return result;
}

SegmentID SegmentImpl::id() const {
  return segment_meta_->id();
}

SegmentMeta::Ptr SegmentImpl::meta() const {
  return segment_meta_;
}

void SegmentImpl::doc_id_range(uint64_t *min_id, uint64_t *max_id) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  *min_id = segment_meta_->min_doc_id();
  *max_id = segment_meta_->max_doc_id();
}

uint64_t SegmentImpl::doc_count_snapshot() const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  return doc_ids_.size();
}

uint64_t SegmentImpl::doc_count(const IndexFilter::Ptr filter) {
  uint64_t total = doc_ids_.size();
  if (!filter) {
    return total;
  }
  return total - filter->count_filtered(doc_ids_);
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
  auto segment_doc_id = doc_ids_.size();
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
    auto indexer =
        invert_indexers_ ? (*invert_indexers_)[field->name()] : nullptr;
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
    if (vector_index_params->quantize_type() != QuantizeType::UNDEFINED) {
      m_indexer = get_memory_quant_vector_indexer(field->name());
      if (m_indexer) {
        indexers.push_back(m_indexer);
      } else if (vector_index_params->quantize_type() !=
                     QuantizeType::UNIFORM_UINT7 &&
                 vector_index_params->quantize_type() !=
                     QuantizeType::UNIFORM_UINT8 &&
                 vector_index_params->quantize_type() !=
                     QuantizeType::UNIFORM_UINT4 &&
                 vector_index_params->quantize_type() != QuantizeType::PQ) {
        LOG_ERROR("quant vector indexer not found for field %s",
                  field->name().c_str());
        return Status::InternalError(
            "quant vector indexer not found for field: ", field->name());
      }
      // Global quantizers train during optimize; writer queries use raw Flat.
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

Status SegmentImpl::prepare_append(Doc &doc, bool replay,
                                   std::unique_lock<std::shared_mutex> *segment,
                                   PublicationLock *collection) {
  auto prepare = [&](auto &&work) -> Status {
    if (!collection || !writing_fts_) {
      return work();
    }
    // Schema and writer serialization still pin this writer. Readers can use
    // the published roots and forward rows while the next row is private.
    segment->unlock();
    collection->unlock();
    AILEGO_DEFER([&] {
      collection->lock();
      segment->lock();
    });
    return work();
  };
  if (!replay && (finishing_memory_block_ || ready_for_dump_block() ||
                  (writing_fts_ && wal_file_ &&
                   writing_fts_->needs_checkpoint(wal_file_->size_bytes())))) {
    if (collection && writing_fts_) {
      // Finish all run I/O before switching forward components or publishing
      // the checkpoint. These later steps change the visible segment state.
      auto status = prepare([&] { return writing_fts_->flush(); });
      CHECK_RETURN_STATUS(status);
    }
    auto status = flush_unsafe();
    CHECK_RETURN_STATUS(status);
  }
  if (doc_id_allocator_.load() == UINT64_MAX || doc_ids_.size() >= UINT32_MAX) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            "Segment document domain exhausted"};
  }
  // Capacity rollover and initialization must precede logging this operation.
  // Check block ID headroom after any auto-flush rotation so exhaustion
  // cannot leave an unreplayable WAL on disk.
  if (!memory_store_) {
    auto s = ensure_writing_block_id_headroom();
    CHECK_RETURN_STATUS(s);
    s = init_memory_components();
    CHECK_RETURN_STATUS(s);
  }
  return prepare([&] { return prepare_fts_document(doc); });
}

Status SegmentImpl::internal_insert(Doc &doc, uint64_t previous_id,
                                    const FtsIndexer::PreparedWrite *legacy) {
  uint64_t g_doc_id = doc_id_allocator_.fetch_add(1);
  doc.set_doc_id(g_doc_id);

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
  if (legacy) {
    for (const auto &[column, tokens] : *legacy) {
      if (!tokens) {
        const auto &name = column->field_schema()->name();
        s = fts_indexer_->insert(name, doc_ids_.size(),
                                 doc.get_ref<std::string>(name));
        CHECK_RETURN_STATUS(s);
        continue;
      }
      auto result = column->insert_tokens(doc_ids_.size(), *tokens);
      if (!result) {
        return result.error();
      }
    }
  } else {
    s = insert_fts_indexer(doc);
    CHECK_RETURN_STATUS(s);
  }
  // write vector index
  s = insert_vector_indexer(doc);
  if (!s.ok() && s != Status::AlreadyExists()) {
    return s;
  }

  auto &mem_block = segment_meta_->writing_forward_block().value();
  mem_block.max_doc_id_ = g_doc_id;
  mem_block.doc_count_ = mem_block.doc_count_ + 1;

  {
    std::lock_guard<std::shared_mutex> doc_id_lock(doc_ids_mtx_);
    doc_ids_.push_back(g_doc_id);
  }

  return Status::OK();
}

Status SegmentImpl::internal_update(Doc &doc) {
  return internal_insert(doc, doc.doc_id());
}

Status SegmentImpl::internal_delete(const Doc &doc) {
  // Keep the row visible and retryable if removing its primary key fails.
  if (!doc.pk_ref().empty()) {
    auto s = id_map_->remove(doc.pk_ref());
    CHECK_RETURN_STATUS(s);
  }
  delete_store_->mark_deleted(doc.doc_id());
  return Status::OK();
}

Status SegmentImpl::apply_logged(Doc &doc,
                                 std::unique_lock<std::shared_mutex> *segment,
                                 PublicationLock *collection) {
  // Size the complete row before rollover, tokenization or direct-run I/O.
  // Bind the epoch and sequence only after a possible checkpoint.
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

  if (writing_fts_) {
    auto size_status = WalOperation::CheckPayloadSize(bytes.size());
    CHECK_RETURN_STATUS(size_status);
  }
  bool logged = false;
  bool published = false;
  AILEGO_DEFER([&] {
    if (!logged) {
      if (prepared_fts_) {
        writing_fts_->cancel(std::move(prepared_fts_));
      }
      return;
    }
    if (!published) {
      if (prepared_fts_) {
        writing_fts_->cancel(std::move(prepared_fts_));
      }
      if (version_manager_) {
        version_manager_->mark_requires_recovery();
      }
    }
  });
  if (doc.get_operator() != Operator::DELETE) {
    auto s = prepare_append(doc, false, segment, collection);
    CHECK_RETURN_STATUS(s);
  } else if (writing_fts_ && wal_file_ &&
             writing_fts_->needs_checkpoint(wal_file_->size_bytes())) {
    auto status = flush_unsafe();
    CHECK_RETURN_STATUS(status);
  }
  FtsIndexer::PreparedWrite legacy;
  if (fts_indexer_) {
    auto s = fts_indexer_->prepare_write(doc, &legacy);
    CHECK_RETURN_STATUS(s);
  }
  auto status = append_wal(
      doc, {reinterpret_cast<const char *>(bytes.data()), bytes.size()});
  CHECK_RETURN_STATUS(status);
  logged = true;
  std::vector<uint8_t>().swap(bytes);
  switch (doc.get_operator()) {
    case Operator::INSERT:
    case Operator::UPDATE:
      status = internal_insert(doc,
                               doc.get_operator() == Operator::INSERT
                                   ? INVALID_DOC_ID
                                   : doc.doc_id(),
                               fts_indexer_ ? &legacy : nullptr);
      break;
    case Operator::DELETE:
      status = internal_delete(doc);
      break;
    default:
      status = Status::InternalError("Unresolved WAL operation");
  }
  if (status.ok()) {
    published = true;
  }
  return status;
}

Status SegmentImpl::insert(Doc &doc, PublicationLock *publication) {
  std::unique_lock<std::shared_mutex> lock(seg_mtx_);
  CHECK_RETURN_STATUS(check_writable());

  uint64_t existing_id;
  auto s = id_map_->get(doc.pk_ref(), &existing_id);
  CHECK_RETURN_STATUS(s);
  // Deleting by filter leaves the primary key mapped to a deleted document.
  if (existing_id != INVALID_DOC_ID &&
      !delete_store_->is_deleted(existing_id)) {
    return Status::AlreadyExists("doc with id '", doc.pk_ref(),
                                 "' already exists");
  }

  doc.set_operator(Operator::INSERT);

  // append WAL
  return apply_logged(doc, &lock, publication);
}

Status SegmentImpl::update(Doc &doc, uint64_t previous_id,
                           PublicationLock *publication) {
  std::unique_lock<std::shared_mutex> lock(seg_mtx_);
  CHECK_RETURN_STATUS(check_writable());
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
  return apply_logged(doc, &lock, publication);
}

Status SegmentImpl::upsert(Doc &doc, PublicationLock *publication) {
  std::unique_lock<std::shared_mutex> lock(seg_mtx_);
  CHECK_RETURN_STATUS(check_writable());

  // Resolve replacement once, under writer exclusion. Replay must not infer
  // the old document from an IDMap that could already contain later writes.
  uint64_t previous_id;
  auto s = id_map_->get(doc.pk_ref(), &previous_id);
  CHECK_RETURN_STATUS(s);
  const bool replacing = previous_id != INVALID_DOC_ID;
  const auto input_id = doc.doc_id();
  if (replacing) {
    doc.set_doc_id(previous_id);
  }
  doc.set_operator(replacing ? Operator::UPDATE : Operator::INSERT);
  s = apply_logged(doc, &lock, publication);
  doc.set_operator(Operator::UPSERT);
  if (!s.ok()) {
    doc.set_doc_id(input_id);
  }
  return s;
}

Status SegmentImpl::Delete(const std::string &pk) {
  std::lock_guard lock(seg_mtx_);
  CHECK_RETURN_STATUS(check_writable());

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

  return apply_logged(mutable_doc);
}

// Note: Here we have no way to determine if g_doc_id is valid
Status SegmentImpl::Delete(uint64_t g_doc_id) {
  std::lock_guard lock(seg_mtx_);
  CHECK_RETURN_STATUS(check_writable());
  if (delete_store_->is_deleted(g_doc_id)) {
    return Status::NotFound("g_doc_id:", g_doc_id, " already deleted");
  }

  Doc mutable_doc;
  mutable_doc.set_doc_id(g_doc_id);
  mutable_doc.set_operator(Operator::DELETE);

  return apply_logged(mutable_doc);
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

arrow::Result<Doc::Ptr> SegmentImpl::fetch_direct_doc_unsafe(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &schema, int row) const {
  const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
  const auto &offsets = get_persist_block_offsets(BlockType::SCALAR);
  if (row < 0 || static_cast<size_t>(row) >= doc_ids_.size() ||
      blocks.empty() || blocks.size() != persist_stores_.size()) {
    return Doc::Ptr(nullptr);
  }

  // Fast path: when all persisted blocks share the anchor layout, check
  // whether the single owning block contains every requested column.
  if (blocks.size() == offsets.size()) {
    const auto end = std::upper_bound(offsets.begin(), offsets.end(), row);
    if (end != offsets.begin()) {
      const size_t i = end - offsets.begin() - 1;
      if (static_cast<uint64_t>(row - offsets[i]) < blocks[i].doc_count_) {
        bool all_in_block = true;
        // Keep this metadata check: a dropped/re-added column can still be
        // present in an old physical file while absent logically.
        for (const auto &column : columns) {
          if (!blocks[i].contain_column(column)) {
            all_in_block = false;
            break;
          }
        }
        if (all_in_block) {
          auto *store =
              dynamic_cast<BufferPoolForwardStore *>(persist_stores_[i].get());
          return store ? store->fetch_doc_result(
                             columns, schema, row - offsets[i], doc_ids_[row])
                       : arrow::Result<Doc::Ptr>(Doc::Ptr(nullptr));
        }
      }
    }
  }

  // Multi-file persisted path (e.g. post-add_column): route each column to its
  // owning BufferPoolForwardStore and materialize directly into the final Doc
  // one column at a time without accumulating row-wide Arrow Scalars.
  if (columns.size() < 2 || !schema ||
      schema->num_fields() != static_cast<int>(columns.size()) ||
      columns[0] != GLOBAL_DOC_ID || columns[1] != USER_ID) {
    return Doc::Ptr(nullptr);
  }

  struct DirectStoreGroup {
    BufferPoolForwardStore *store{nullptr};
    int block_row{-1};
    std::vector<std::string> cols;
    std::vector<std::shared_ptr<arrow::Field>> fields;
  };
  std::vector<DirectStoreGroup> groups;
  const std::string anchor_col =
      !blocks[0].columns().empty() ? blocks[0].columns()[0] : std::string{};
  for (size_t col_idx = 0; col_idx < columns.size(); ++col_idx) {
    const std::string &col = columns[col_idx];
    const std::string &filter_col =
        ((col == GLOBAL_DOC_ID || col == USER_ID) && !anchor_col.empty())
            ? anchor_col
            : col;
    BufferPoolForwardStore *target_store = nullptr;
    int block_row = -1;
    int current_offset = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
      if (!blocks[b].contain_column(filter_col)) continue;
      const int doc_count = static_cast<int>(blocks[b].doc_count_);
      if (row >= current_offset && row < current_offset + doc_count) {
        if (blocks[b].contain_column(col)) {
          target_store =
              dynamic_cast<BufferPoolForwardStore *>(persist_stores_[b].get());
          block_row = row - current_offset;
        }
        break;
      }
      current_offset += doc_count;
    }
    if (!target_store || block_row < 0) {
      return Doc::Ptr(nullptr);
    }
    auto it = std::find_if(
        groups.begin(), groups.end(), [&](const DirectStoreGroup &g) {
          return g.store == target_store && g.block_row == block_row;
        });
    if (it == groups.end()) {
      groups.push_back(
          {target_store, block_row, {col}, {schema->field(col_idx)}});
    } else {
      it->cols.push_back(col);
      it->fields.push_back(schema->field(col_idx));
    }
  }

  auto doc = std::make_shared<Doc>();
  for (const auto &group : groups) {
    ARROW_ASSIGN_OR_RAISE(const bool ok,
                          group.store->fetch_doc_fields_result(
                              group.cols, group.fields, group.block_row,
                              doc_ids_[row], doc.get()));
    if (!ok) {
      return Doc::Ptr(nullptr);
    }
  }
  return doc;
}

namespace {
Status ForwardReadError(const arrow::Status &status) {
  if (status.IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
  }
  return Status::InternalError("Forward read failed: ", status.ToString());
}
}  // namespace

Doc::Ptr SegmentImpl::fetch(
    uint64_t g_doc_id,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) {
  auto result = fetch_doc_result(g_doc_id, output_fields, include_vector);
  return result.has_value() ? std::move(result.value()) : nullptr;
}

Result<Doc::Ptr> SegmentImpl::fetch_doc_result(
    uint64_t g_doc_id,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) try {
  // Shared so concurrent Fetch calls do not serialize.
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);

  if (g_doc_id > segment_meta_->max_doc_id()) {
    LOG_ERROR("g_doc_id[%zu] not exist in segment[%d] ", (size_t)g_doc_id,
              id());
    return Doc::Ptr(nullptr);
  }

  int segment_doc_id = 0;
  auto it = std::lower_bound(doc_ids_.begin(), doc_ids_.end(), g_doc_id);
  if (it != doc_ids_.end() && *it == g_doc_id) {
    segment_doc_id = static_cast<int>(std::distance(doc_ids_.begin(), it));
  } else {
    LOG_ERROR(
        "g_doc_id[%zu] not found in doc_ids_[%zu], min_doc_id[%zu] "
        "max_doc_id[%zu], meta[%s]",
        (size_t)g_doc_id, doc_ids_.size(), (size_t)doc_ids_.front(),
        (size_t)doc_ids_.back(), segment_meta_->to_string_formatted().c_str());
    return Doc::Ptr(nullptr);
  }

  FetchProjection local_projection;
  std::shared_ptr<const FetchProjection> cached_projection;
  const FetchProjection *projection;
  if (!output_fields.has_value()) {
    cached_projection = default_fetch_projection();
    if (!cached_projection) return Doc::Ptr(nullptr);
    projection = cached_projection.get();
  } else {
    if (!build_fetch_projection(output_fields, local_projection))
      return Doc::Ptr(nullptr);
    projection = &local_projection;
  }
  const auto &forward_columns = projection->columns;
  const auto &result_schema = projection->schema;

  return fetch_doc_locked(segment_doc_id, g_doc_id, forward_columns,
                          result_schema, include_vector);
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Insufficient memory to fetch document"));
}

Result<Doc::Ptr> SegmentImpl::fetch_doc_locked(
    int segment_doc_id, uint64_t g_doc_id,
    const std::vector<std::string> &forward_columns,
    const std::shared_ptr<arrow::Schema> &result_schema,
    bool include_vector) const try {
  if (!options_.enable_mmap_ && result_schema) {
    auto direct =
        fetch_direct_doc_unsafe(forward_columns, result_schema, segment_doc_id);
    if (!direct.ok()) {
      return tl::make_unexpected(ForwardReadError(direct.status()));
    }
    if (*direct) {
      auto doc = std::move(*direct);
      if (include_vector && !collection_schema_->vector_fields().empty()) {
        if (!populate_doc_vectors_unsafe(segment_doc_id, g_doc_id, doc.get())) {
          return Doc::Ptr(nullptr);
        }
      }
      return doc;
    }
  }

  // fetch forward columns
  auto exec_batch_res = fetch_exec_unsafe(forward_columns, segment_doc_id);
  if (!exec_batch_res.ok()) {
    return tl::make_unexpected(ForwardReadError(exec_batch_res.status()));
  }
  auto exec_batch = std::move(*exec_batch_res);
  if (!exec_batch) {
    LOG_ERROR("Fetch failed, doc_id: %zu", (size_t)g_doc_id);
    return Doc::Ptr(nullptr);
  }
  if (exec_batch->length != 1) {
    LOG_ERROR("Fetch failed, doc_id: %zu, num_rows: %zu != 1", (size_t)g_doc_id,
              (size_t)exec_batch->length);
    return Doc::Ptr(nullptr);
  }

  if (exec_batch->num_values() != (int)forward_columns.size()) {
    LOG_ERROR("table column size error, expect %zu, actual %d",
              forward_columns.size(), exec_batch->num_values());
    return Doc::Ptr(nullptr);
  }

  auto doc = std::make_shared<Doc>();

  // column 0 is the global doc_id
  const auto &doc_id_scalar = (*exec_batch)[0].scalar();
  if (!doc_id_scalar || !doc_id_scalar->is_valid ||
      doc_id_scalar->type->id() != arrow::Type::UINT64) {
    LOG_ERROR("Expected a valid uint64 global doc id");
    return Doc::Ptr(nullptr);
  }
  doc->set_doc_id(
      static_cast<const arrow::UInt64Scalar &>(*doc_id_scalar).value);

  // column 1 is the uid(pk)
  if (auto str_scalar = std::dynamic_pointer_cast<arrow::StringScalar>(
          (*exec_batch)[1].scalar())) {
    doc->set_pk(std::string(str_scalar->view()));
  } else {
    LOG_ERROR("Primary key scalar is not of string type");
    return Doc::Ptr(nullptr);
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
  if (!populate_doc_vectors_unsafe(segment_doc_id, g_doc_id, doc.get())) {
    return Doc::Ptr(nullptr);
  }
  return doc;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Insufficient memory to fetch document"));
}

bool SegmentImpl::populate_doc_vectors_unsafe(int segment_doc_id,
                                              uint64_t g_doc_id,
                                              Doc *doc) const {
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
          return false;
        }
        const auto &vector_buffer = fetch_result.value();
        auto status =
            ConvertVectorDataBufferToDocField(field, vector_buffer, doc);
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
          auto status =
              ConvertVectorDataBufferToDocField(field, vector_buffer, doc);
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
  return true;
}

DocPtrList SegmentImpl::fetch_batch(
    const std::vector<uint64_t> &doc_ids,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) {
  auto result = fetch_batch_result(doc_ids, output_fields, include_vector);
  return result.has_value() ? std::move(result.value()) : DocPtrList{};
}

Result<DocPtrList> SegmentImpl::fetch_batch_result(
    const std::vector<uint64_t> &doc_ids,
    const std::optional<std::vector<std::string>> &output_fields,
    bool include_vector) try {
  if (include_vector || doc_ids.size() < 2) {
    return Segment::fetch_batch_result(doc_ids, output_fields, include_vector);
  }
  return options_.enable_mmap_ ? fetch_batch_mmap(doc_ids, output_fields)
                               : fetch_batch_buffered(doc_ids, output_fields);
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Insufficient memory to fetch documents"));
}

Result<DocPtrList> SegmentImpl::fetch_batch_mmap(
    const std::vector<uint64_t> &doc_ids,
    const std::optional<std::vector<std::string>> &output_fields) {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  auto fallback = [&]() -> Result<DocPtrList> {
    lock.unlock();
    return Segment::fetch_batch_result(doc_ids, output_fields, false);
  };
  const auto columns = fetch_columns(output_fields);
  // Keep shared layouts (including pending rows) batched. Across column
  // files, read one document at a time so variable-width values from many
  // IPC batches need not fit in a single Arrow array.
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
    auto it = std::lower_bound(doc_ids_.begin(), doc_ids_.end(), doc_ids[pos]);
    if (it == doc_ids_.end() || *it != doc_ids[pos]) continue;
    rows.push_back(static_cast<int>(it - doc_ids_.begin()));
    positions.push_back(pos);
  }
  if (rows.empty()) return result;
  auto table_res = fetch_unsafe(columns, rows);
  if (!table_res.ok()) {
    return tl::make_unexpected(ForwardReadError(table_res.status()));
  }
  auto table = std::move(*table_res);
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

Result<DocPtrList> SegmentImpl::fetch_batch_buffered(
    const std::vector<uint64_t> &doc_ids,
    const std::optional<std::vector<std::string>> &output_fields) {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  auto fallback = [&]() -> Result<DocPtrList> {
    lock.unlock();
    return Segment::fetch_batch_result(doc_ids, output_fields, false);
  };
  FetchProjection custom_projection;
  std::shared_ptr<const FetchProjection> cached_projection;
  const FetchProjection *projection = nullptr;
  if (!output_fields.has_value()) {
    cached_projection = default_fetch_projection();
    projection = cached_projection.get();
  } else if (build_fetch_projection(output_fields, custom_projection)) {
    projection = &custom_projection;
  }
  const std::vector<std::string> fallback_columns =
      projection ? std::vector<std::string>{} : fetch_columns(output_fields);
  const auto &columns = projection ? projection->columns : fallback_columns;
  const auto &result_schema =
      projection ? projection->schema : std::shared_ptr<arrow::Schema>{};

  struct RowTarget {
    int row;
    size_t pos;
  };
  DocPtrList result(doc_ids.size());
  std::vector<RowTarget> targets;
  targets.reserve(doc_ids.size());
  for (size_t pos = 0; pos < doc_ids.size(); ++pos) {
    auto it = std::lower_bound(doc_ids_.begin(), doc_ids_.end(), doc_ids[pos]);
    if (it == doc_ids_.end() || *it != doc_ids[pos]) continue;
    targets.push_back({static_cast<int>(it - doc_ids_.begin()), pos});
  }
  if (targets.empty()) return result;

  // Sort by physical segment row so chunked reads follow physical order and
  // preserve caller output positions via `pos`.
  std::sort(targets.begin(), targets.end(),
            [](const RowTarget &a, const RowTarget &b) {
              return a.row < b.row || (a.row == b.row && a.pos < b.pos);
            });

  // Pre-resolve FieldSchema pointers once under seg_mtx_ to avoid O(B * C)
  // schema lookups in the block loop. Exclude GLOBAL_DOC_ID from storage reads
  // because doc_ids already carries the resolved global doc IDs in memory,
  // avoiding unnecessary cold Parquet column/footer reads when all other
  // columns are already cached.
  std::vector<std::string> store_columns;
  std::vector<const FieldSchema *> store_col_fields;
  std::vector<std::shared_ptr<arrow::Field>> store_fields;
  store_columns.reserve(columns.size());
  store_col_fields.reserve(columns.size());
  if (result_schema) {
    store_fields.reserve(columns.size());
  }
  for (size_t col = 0; col < columns.size(); ++col) {
    const auto &name = columns[col];
    if (name == GLOBAL_DOC_ID) continue;
    const FieldSchema *field = nullptr;
    if (name != USER_ID) {
      field = collection_schema_->get_field(name);
      if (!field) return fallback();
    }
    store_columns.push_back(name);
    store_col_fields.push_back(field);
    if (result_schema) {
      store_fields.push_back(result_schema->field(static_cast<int>(col)));
    }
  }
  const std::shared_ptr<arrow::Schema> store_schema =
      result_schema ? arrow::schema(std::move(store_fields)) : nullptr;

  // Partition sorted targets by persisted primary data block (identified by
  // GLOBAL_DOC_ID so sibling files added by DDL do not split logical row
  // ranges), plus one trailing range for any rows in the writing store.
  // Validate the shared column layout once per request under seg_mtx_ so each
  // physical block reads its target store directly without re-scanning all B
  // blocks in fetch_shared_block() (avoiding O(B^2 * C^2) layout checks).
  struct PhysicalRange {
    int begin;
    int end;
    BaseForwardStore *store;
  };
  std::vector<PhysicalRange> primary_ranges;
  const auto &scalar_blocks = get_persist_block_metas(BlockType::SCALAR);
  const auto &scalar_offsets = get_persist_block_offsets(BlockType::SCALAR);
  const bool can_try_direct = store_schema != nullptr &&
                              !store_columns.empty() &&
                              scalar_blocks.size() == scalar_offsets.size() &&
                              scalar_blocks.size() == persist_stores_.size();

  auto block_has_all_columns = [&](const BlockMeta &block) {
    if (block.columns_.size() < store_columns.size()) return false;
    std::unordered_set<std::string_view> block_cols;
    block_cols.reserve(block.columns_.size() * 2);
    for (const auto &col : block.columns_) {
      block_cols.emplace(col);
    }
    for (const auto &col : store_columns) {
      if (block_cols.find(col) == block_cols.end()) return false;
    }
    return true;
  };

  bool shared_persisted_layout = can_try_direct;
  bool prev_block_has_all = false;
  int primary_row_end = 0;
  primary_ranges.reserve(scalar_blocks.size() + 1);
  for (size_t i = 0; i < scalar_blocks.size(); ++i) {
    const auto &block = scalar_blocks[i];
    if (shared_persisted_layout) {
      if (scalar_offsets[i] != primary_row_end || !persist_stores_[i]) {
        shared_persisted_layout = false;
      } else {
        const bool has_all =
            (i > 0 && block.columns_ == scalar_blocks[i - 1].columns_)
                ? prev_block_has_all
                : block_has_all_columns(block);
        prev_block_has_all = has_all;
        if (!has_all) shared_persisted_layout = false;
      }
    }
    if (!block.contain_column(GLOBAL_DOC_ID) || block.doc_count_ == 0) continue;
    const int begin = primary_row_end;
    primary_row_end += static_cast<int>(block.doc_count_);
    primary_ranges.push_back(
        {begin, primary_row_end,
         shared_persisted_layout ? persist_stores_[i].get() : nullptr});
  }
  if (!shared_persisted_layout) {
    for (auto &range : primary_ranges) range.store = nullptr;
  }
  if (primary_ranges.empty() && !scalar_blocks.empty() &&
      !scalar_blocks[0].columns().empty()) {
    const auto &anchor_col = scalar_blocks[0].columns()[0];
    primary_row_end = 0;
    for (const auto &block : scalar_blocks) {
      if (!block.contain_column(anchor_col) || block.doc_count_ == 0) continue;
      const int begin = primary_row_end;
      primary_row_end += static_cast<int>(block.doc_count_);
      primary_ranges.push_back({begin, primary_row_end, nullptr});
    }
  }

  if (shared_persisted_layout && !primary_ranges.empty()) {
    LOG_DEBUG("Batch fetch shared layout validated once across %zu blocks",
              primary_ranges.size());
  }

  auto table_matches_schema = [&](const TablePtr &table, size_t expected_rows) {
    if (!table || table->num_rows() != static_cast<int64_t>(expected_rows) ||
        table->num_columns() != static_cast<int>(store_columns.size()) ||
        !table->Validate().ok()) {
      return false;
    }
    if (store_schema) {
      for (size_t col = 0; col < store_columns.size(); ++col) {
        if (table->field(col)->name() != store_columns[col] ||
            !table->column(col)->type()->Equals(
                store_schema->field(static_cast<int>(col))->type())) {
          return false;
        }
      }
    }
    return true;
  };

  std::vector<int> chunk_rows;
  size_t range_begin = 0;
  while (range_begin < targets.size()) {
    auto end_it = std::upper_bound(
        primary_ranges.begin(), primary_ranges.end(), targets[range_begin].row,
        [](int row, const PhysicalRange &range) { return row < range.end; });
    size_t range_end = targets.size();
    int block_row_begin = primary_row_end;
    BaseForwardStore *direct_store = nullptr;
    const bool pending = end_it == primary_ranges.end();
    if (!pending) {
      block_row_begin = end_it->begin;
      direct_store = end_it->store;
      const int block_end = end_it->end;
      range_end = range_begin + 1;
      while (range_end < targets.size() && targets[range_end].row < block_end) {
        ++range_end;
      }
    } else if (!store_columns.empty()) {
      const auto &writing = segment_meta_->writing_forward_block();
      if (!memory_store_ || !writing || !block_has_all_columns(*writing) ||
          static_cast<uint32_t>(targets.back().row - primary_row_end) >=
              writing->doc_count()) {
        return fallback();
      }
      direct_store = memory_store_.get();
      LOG_DEBUG("Batch fetch direct pending range of %zu rows",
                range_end - range_begin);
    }

    size_t chunk_size = range_end - range_begin;
    size_t start = range_begin;
    size_t single_row_remaining = 0;
    size_t single_row_backoff = 1;
    size_t consecutive_batch_successes = 0;
    size_t batch_probe_interval = 1;
    bool recover_from_small_chunk = false;
    bool last_was_upward_probe = false;
    while (start < range_end) {
      if (store_columns.empty()) {
        const size_t count = range_end - start;
        for (size_t i = 0; i < count; ++i) {
          auto doc = std::make_shared<Doc>();
          doc->set_doc_id(doc_ids[targets[start + i].pos]);
          result[targets[start + i].pos] = std::move(doc);
        }
        start = range_end;
        continue;
      }
      if (single_row_remaining > 0) {
        if (!result_schema) return fallback();
        auto single_res =
            fetch_doc_locked(targets[start].row, doc_ids[targets[start].pos],
                             columns, result_schema, false);
        if (!single_res.has_value()) {
          return tl::make_unexpected(single_res.error());
        }
        result[targets[start].pos] = std::move(single_res.value());
        ++start;
        --single_row_remaining;
        if (single_row_remaining == 0 && start < range_end) {
          // After a bounded single-row streak, probe batched reads again so a
          // leading wide row does not trap subsequent narrow rows in 1-by-1
          // streaming decodes.
          chunk_size = std::min<size_t>(2, range_end - start);
          last_was_upward_probe = true;
        }
        continue;
      }
      // Keep each MemForwardStore Take within one source batch, even on retry.
      const size_t count =
          pending ? 1 : std::min(chunk_size, range_end - start);
      chunk_rows.resize(count);

      arrow::Result<TablePtr> table_res =
          arrow::Status::Invalid("uninitialized");
      bool table_validated = false;
      if (direct_store) {
        for (size_t i = 0; i < count; ++i) {
          chunk_rows[i] = targets[start + i].row - block_row_begin;
        }
        table_res = fetch_store_result(direct_store, store_columns, chunk_rows,
                                       /*allow_copy_oom_stream_retry=*/false);
        if (table_res.ok()) {
          if (table_matches_schema(*table_res, count)) {
            table_validated = true;
          } else {
            direct_store = nullptr;
          }
        }
      }
      if (!direct_store) {
        for (size_t i = 0; i < count; ++i) {
          chunk_rows[i] = targets[start + i].row;
        }
        table_res = fetch_unsafe(store_columns, chunk_rows,
                                 /*allow_copy_oom_stream_retry=*/false);
      }

      if (!table_res.ok()) {
        // A valid set of strings or lists can exceed Arrow's offset limit
        // when gathered into one array. Splitting only helps multi-row reads.
        if (table_res.status().IsOutOfMemory() ||
            (count > 1 && table_res.status().IsCapacityError())) {
          const size_t footer_bytes =
              detail::parquet_footer_refusal_bytes(table_res.status());
          if (footer_bytes > 0) {
            // The failed chunk's staging buffers have already been released.
            // If even after reclaiming evictable entries the fixed footer
            // charge cannot fit, halving chunk_size cannot help.
            detail::reclaim_parquet_budget(footer_bytes);
            if (ailego::MemoryLimitPool::get_instance().available() <
                footer_bytes) {
              return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                                table_res.status().message()));
            }
          }
          consecutive_batch_successes = 0;
          if (last_was_upward_probe) {
            batch_probe_interval =
                std::min<size_t>(64, batch_probe_interval * 2);
            last_was_upward_probe = false;
          }
          if (count == 1) {
            if (!result_schema) return fallback();
            // Single-row Arrow table staging did not fit, but column-by-column
            // single-doc materialization only keeps one column live at a time.
            table_res = arrow::Status::Invalid("released");
            auto single_res = fetch_doc_locked(targets[start].row,
                                               doc_ids[targets[start].pos],
                                               columns, result_schema, false);
            if (!single_res.has_value()) {
              return tl::make_unexpected(single_res.error());
            }
            result[targets[start].pos] = std::move(single_res.value());
            ++start;
            recover_from_small_chunk = true;
            single_row_remaining =
                std::min(single_row_backoff, range_end - start);
            single_row_backoff = std::min<size_t>(64, single_row_backoff * 2);
            continue;
          }
          chunk_size = std::max<size_t>(1, count / 2);
          if (chunk_size <= 16) {
            recover_from_small_chunk = true;
          }
          continue;
        }
        return tl::make_unexpected(ForwardReadError(table_res.status()));
      }
      auto table = std::move(*table_res);
      if (!table_validated && !table_matches_schema(table, count)) {
        return fallback();
      }
      DocPtrList docs(count);
      for (size_t i = 0; i < count; ++i) {
        docs[i] = std::make_shared<Doc>();
        docs[i]->set_doc_id(doc_ids[targets[start + i].pos]);
      }
      for (size_t col = 0; col < store_columns.size(); ++col) {
        const auto &name = store_columns[col];
        if (table->field(col)->name() != name) return fallback();
        size_t offset = 0;
        for (const auto &chunk : table->column(col)->chunks()) {
          if (name == USER_ID) {
            auto pks = std::dynamic_pointer_cast<arrow::StringArray>(chunk);
            if (!pks || pks->null_count() != 0) return fallback();
            for (int64_t row = 0; row < pks->length(); ++row) {
              docs[offset + row]->set_pk(std::string(pks->GetView(row)));
            }
          } else {
            if (!ConvertArrowColumnToDocFields(
                     chunk.get(), *store_col_fields[col], docs.begin() + offset)
                     .ok()) {
              return fallback();
            }
          }
          offset += chunk->length();
        }
      }
      // Release budgeted Arrow buffers before fetching the next chunk.
      table.reset();
      for (size_t i = 0; i < count; ++i) {
        result[targets[start + i].pos] = std::move(docs[i]);
      }
      start += count;
      single_row_backoff = 1;
      last_was_upward_probe = false;
      if (recover_from_small_chunk && start < range_end &&
          chunk_size < range_end - start) {
        ++consecutive_batch_successes;
        const size_t required_streak =
            chunk_size <= 2 ? 1 : batch_probe_interval;
        if (consecutive_batch_successes >= required_streak) {
          chunk_size =
              std::min(range_end - start, std::max<size_t>(2, chunk_size * 2));
          consecutive_batch_successes = 0;
          last_was_upward_probe = true;
        }
      }
    }
    range_begin = range_end;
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
  std::shared_lock lock(seg_mtx_);
  if (invert_indexers_) {
    auto column = (*invert_indexers_)[field_name];
    if (column) {
      // Column readers borrow the parent's RocksDB context. A reader retained
      // across publication also pins the database and its original directory.
      return InvertedColumnIndexer::Ptr(
          column.get(),
          [db = invert_indexers_, column](InvertedColumnIndexer *) {});
    }
  }
  return nullptr;
}

const IndexFilter::Ptr SegmentImpl::get_filter(bool stable_rows) {
  if (delete_store_->empty()) {
    return nullptr;
  }
  if (stable_rows) {
    std::shared_lock lock(seg_mtx_);
    // Global IDs remain ordered after compaction, but can have gaps. A
    // positive count still requires the local-to-global mapping.
    if (doc_ids_.empty() ||
        delete_store_->range_count(doc_ids_.front(), doc_ids_.back()) == 0) {
      return nullptr;
    }
  }
  return filter_;
}

Status SegmentImpl::create_all_vector_indexes(
    int concurrency, SegmentMeta::Ptr *segment_meta,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr> *vector_indexers,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        *quant_vector_indexers,
    UnpublishedArtifactGuard *unpublished_artifacts,
    std::atomic<bool> *stop_flag) {
  const auto &vector_fields = collection_schema_->vector_fields();

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_writing_forward_block();

  // Declared before built indexer maps so handles close before cleanup on
  // failure across multi-column builds.
  UnpublishedArtifactGuard local_artifacts(unpublished_artifacts);
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      built_vector_indexers;
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      built_quant_vector_indexers;

  std::set<std::string> vector_field_names;
  for (const auto &field : vector_fields) {
    auto s = create_vector_index(
        field->name(), field->index_params(), concurrency, &new_segment_meta,
        &built_vector_indexers, &built_quant_vector_indexers, &local_artifacts,
        stop_flag);
    CHECK_RETURN_STATUS(s);
    vector_field_names.insert(field->name());
  }

  new_segment_meta->set_indexed_vector_fields(vector_field_names);

  // Stage output map updates locally (declared after local_artifacts) so all
  // handles close before cleanup if staging throws, then hand off via noexcept
  // swaps together with cleanup ownership.
  auto next_vector_indexers = *vector_indexers;
  for (const auto &entry : built_vector_indexers) {
    next_vector_indexers.emplace(entry.first, entry.second);
  }
  auto next_quant_vector_indexers = *quant_vector_indexers;
  for (const auto &entry : built_quant_vector_indexers) {
    next_quant_vector_indexers.emplace(entry.first, entry.second);
  }
  static_assert(noexcept(vector_indexers->swap(next_vector_indexers)));
  static_assert(
      noexcept(quant_vector_indexers->swap(next_quant_vector_indexers)));
  vector_indexers->swap(next_vector_indexers);
  quant_vector_indexers->swap(next_quant_vector_indexers);
  *segment_meta = std::move(new_segment_meta);
  local_artifacts.release_to(unpublished_artifacts);

  return Status::OK();
}

Result<std::pair<BlockID, std::string>> SegmentImpl::allocate_vector_index_path(
    const std::string &column, bool quantized, ReservedBlockIds *reserved) {
  return allocate_index_path(
      [&](BlockID id) {
        return quantized
                   ? FileHelper::MakeQuantizeVectorIndexPath(seg_path_, column,
                                                             id)
                   : FileHelper::MakeVectorIndexPath(seg_path_, column, id);
      },
      reserved);
}

Result<std::pair<BlockID, std::string>> SegmentImpl::allocate_index_path(
    const std::function<std::string(BlockID)> &make_path,
    ReservedBlockIds *reserved) {
  // A legacy manifest does not list crash leftovers. Leave occupied names
  // alone, including dangling symlinks. InstallNew claims the chosen name
  // exclusively if another creator appears after this probe.
  for (;;) {
    BlockID id;
    if (reserved && reserved->next < reserved->end) {
      id = static_cast<BlockID>(reserved->next++);
    } else {
      auto next = try_allocate_block_id();
      if (!next) {
        return tl::make_unexpected(next.error());
      }
      id = *next;
    }
    auto path = make_path(id);
    std::error_code error;
    const auto type = std::filesystem::symlink_status(
                          ailego::FileHelper::PathFromUtf8(path), error)
                          .type();
    if (type == std::filesystem::file_type::not_found &&
        (!error || error == std::errc::no_such_file_or_directory)) {
      return std::make_pair(id, std::move(path));
    }
    if (error || type == std::filesystem::file_type::none) {
      return tl::make_unexpected(Status{
          StatusCode::UNAVAILABLE,
          "Cannot inspect index candidate " + path + ": " + error.message()});
    }
    // The last valid ID was allocated, but its path is already occupied.
    if (id == std::numeric_limits<BlockID>::max()) {
      return tl::make_unexpected(
          Status{StatusCode::RESOURCE_EXHAUSTED, "Index block IDs exhausted"});
    }
  }
}

Result<VectorColumnIndexer::Ptr> SegmentImpl::merge_vector_indexer(
    const std::string &index_file_path, const FieldSchema &field,
    const std::vector<VectorColumnIndexer::Ptr> &source_indexers,
    int concurrency, std::atomic<bool> *stop_flag) {
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return tl::make_unexpected(Status::Cancelled());
  }
  vector_column_params::MergeOptions merge_options;
  merge_options.stop_flag = stop_flag;
  if (concurrency == 0) {
    merge_options.pool = GlobalResource::Instance().optimize_thread_pool();
    merge_options.write_concurrency =
        static_cast<uint32_t>(merge_options.pool->count());
  } else {
    merge_options.write_concurrency = concurrency;
  }

  const bool durable =
      version_manager_ && version_manager_->uses_commit_record();
  if (durable) {
    // Build privately: a failed open or merge must never remove an existing
    // file at the requested block ID.
    auto workspace = fts::FtsTempDirectory::Create(seg_path_);
    if (!workspace) {
      return tl::make_unexpected(workspace.error());
    }
    const auto pending =
        ailego::FileHelper::PathJoin((*workspace)->path(), "vector.proxima");
    auto writer = std::make_shared<VectorColumnIndexer>(pending, field);
    auto s = writer->open({options_.enable_mmap_, true});
    CHECK_RETURN_STATUS_EXPECTED(s);
    // Keep tombstoned vectors: forward rows are unchanged.
    s = writer->merge(source_indexers, nullptr, merge_options);
    CHECK_RETURN_STATUS_EXPECTED(s);
    if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
      return tl::make_unexpected(Status::Cancelled());
    }
    s = writer->close();
    CHECK_RETURN_STATUS_EXPECTED(s);
    writer.reset();

    s = DurableFile::InstallNew(pending, index_file_path);
    CHECK_RETURN_STATUS_EXPECTED(s);
    // The exclusive installation established ownership. Roll back an incomplete
    // publication only after the reader has released its native handles.
    bool complete = false;
    AILEGO_DEFER([&] {
      if (!complete && !FileHelper::RemoveFile(index_file_path)) {
        LOG_WARN("Cannot remove incomplete vector index %s",
                 index_file_path.c_str());
      }
    });
    auto indexer =
        std::make_shared<VectorColumnIndexer>(index_file_path, field);
    s = indexer->open({options_.enable_mmap_, false, true});
    CHECK_RETURN_STATUS_EXPECTED(s);
    complete = true;
    return indexer;
  }

  auto vector_indexer =
      std::make_shared<VectorColumnIndexer>(index_file_path, field);
  vector_column_params::ReadOptions options{options_.enable_mmap_, true};
  const auto open_status = vector_indexer->open(options);
  CHECK_RETURN_STATUS_EXPECTED(open_status);
  // Release mappings before the caller's artifact guard unlinks the file.
  bool keep_output = false;
  AILEGO_DEFER([&] {
    if (!keep_output) vector_indexer->close();
  });
  // Keep tombstoned vectors: forward rows are unchanged.
  auto s = vector_indexer->merge(source_indexers, nullptr, merge_options);
  CHECK_RETURN_STATUS_EXPECTED(s);
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return tl::make_unexpected(Status::Cancelled());
  }
  s = vector_indexer->flush();
  CHECK_RETURN_STATUS_EXPECTED(s);

  keep_output = true;
  return vector_indexer;
}

Status SegmentImpl::create_vector_index(
    const std::string &column, const IndexParams::Ptr &index_params,
    int concurrency, SegmentMeta::Ptr *segment_meta,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr> *vector_indexers,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        *quant_vector_indexers,
    UnpublishedArtifactGuard *unpublished_artifacts,
    std::atomic<bool> *stop_flag) {
  if (stop_flag && stop_flag->load(std::memory_order_relaxed))
    return Status::Cancelled();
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

  // Declared before newly opened indexers so handles close before cleanup.
  UnpublishedArtifactGuard local_artifacts(unpublished_artifacts);
  VectorColumnIndexer::Ptr new_vector_indexer;
  VectorColumnIndexer::Ptr new_quant_indexer;

  auto vector_index_params =
      std::dynamic_pointer_cast<VectorIndexParams>(index_params);

  if (vector_index_params->quantize_type() == QuantizeType::UNDEFINED) {
    auto field_with_new_index_params = std::make_shared<FieldSchema>(*field);
    field_with_new_index_params->set_index_params(index_params);

    auto output = allocate_vector_index_path(column, false);
    if (!output) {
      return output.error();
    }
    const auto &[block_id, index_file_path] = *output;
    local_artifacts.add_file(index_file_path);
    auto vector_indexer =
        merge_vector_indexer(index_file_path, *field_with_new_index_params,
                             vector_indexers_[column], concurrency, stop_flag);
    if (!vector_indexer.has_value()) {
      return vector_indexer.error();
    }

    new_vector_indexer = std::move(vector_indexer.value());

    new_segment_meta->remove_vector_persisted_block(column);
    BlockMeta block;
    block.set_id(block_id);
    block.set_type(BlockType::VECTOR_INDEX);
    block.set_columns({column});
    block.set_min_doc_id(doc_ids_.front());
    block.set_max_doc_id(doc_ids_.back());
    block.set_doc_count(doc_ids_.size());
    new_segment_meta->add_persisted_block(block);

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

    const bool need_flat_rebuild =
        !(vector_index_params->metric_type() ==
              original_index_params->metric_type() &&
          vector_indexers_[column].size() == 1 &&
          current_flat_data_type == desired_flat_data_type);
    // Reserve both IDs before building either index. Occupied names can
    // consume a reservation, so keep probing for a free path in that case.
    const size_t count = need_flat_rebuild ? 2 : 1;
    auto first = try_allocate_block_ids(count);
    if (!first) {
      return first.error();
    }
    ReservedBlockIds reserved{*first, uint64_t{*first} + count};

    if (need_flat_rebuild) {
      auto field_with_flat = std::make_shared<FieldSchema>(*field);
      field_with_flat->set_index_params(MakeDefaultVectorIndexParams(
          vector_index_params->metric_type(),
          vector_index_params->use_flat_contiguous_memory(),
          configured_flat_data_type));

      auto output = allocate_vector_index_path(column, false, &reserved);
      if (!output) {
        return output.error();
      }
      const auto &[block_id, index_file_path] = *output;
      local_artifacts.add_file(index_file_path);
      auto vector_indexer = merge_vector_indexer(
          index_file_path, *field_with_flat, vector_indexers_[column],
          concurrency, stop_flag);
      if (!vector_indexer.has_value()) {
        return vector_indexer.error();
      }

      new_vector_indexer = std::move(vector_indexer.value());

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
        raw_vector_provider = new_vector_indexer->create_index_provider();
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

    auto output = allocate_vector_index_path(column, true, &reserved);
    if (!output) {
      return output.error();
    }
    const auto &[quant_block_id, index_file_path] = *output;
    local_artifacts.add_file(index_file_path);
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

    auto vector_indexer =
        merge_vector_indexer(index_file_path, *field_for_quantize,
                             *quantize_sources, concurrency, stop_flag);
    if (!vector_indexer.has_value()) {
      return vector_indexer.error();
    }

    new_quant_indexer = std::move(vector_indexer.value());

    new_segment_meta->remove_vector_persisted_block(column, true);
    BlockMeta block;
    block.set_id(quant_block_id);
    block.set_type(BlockType::VECTOR_INDEX_QUANTIZE);
    block.set_columns({column});
    block.set_min_doc_id(meta()->min_doc_id());
    block.set_max_doc_id(meta()->max_doc_id());
    block.set_doc_count(meta()->doc_count());
    new_segment_meta->add_persisted_block(block);
  }

  // Stage output map updates locally (declared after local_artifacts) so all
  // handles close before cleanup if staging throws, then hand off via noexcept
  // swaps together with cleanup ownership.
  std::optional<std::unordered_map<std::string, VectorColumnIndexer::Ptr>>
      next_vector_indexers;
  if (new_vector_indexer) {
    next_vector_indexers = *vector_indexers;
    next_vector_indexers->emplace(column, new_vector_indexer);
  }
  std::optional<std::unordered_map<std::string, VectorColumnIndexer::Ptr>>
      next_quant_vector_indexers;
  if (new_quant_indexer) {
    next_quant_vector_indexers = *quant_vector_indexers;
    next_quant_vector_indexers->emplace(column, new_quant_indexer);
  }
  if (next_vector_indexers) {
    vector_indexers->swap(*next_vector_indexers);
  }
  if (next_quant_vector_indexers) {
    quant_vector_indexers->swap(*next_quant_vector_indexers);
  }
  *segment_meta = std::move(new_segment_meta);
  local_artifacts.release_to(unpublished_artifacts);

  return Status::OK();
}

Status SegmentImpl::drop_vector_index(
    const std::string &column, SegmentMeta::Ptr *segment_meta,
    std::unordered_map<std::string, VectorColumnIndexer::Ptr> *vector_indexers,
    fts::FtsFileOwner::Pointer *candidate,
    UnpublishedArtifactGuard *unpublished_artifacts) {
  auto field = collection_schema_->get_vector_field(column);
  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_writing_forward_block();
  new_segment_meta->add_indexed_vector_field(column);

  if (*field->index_params() == DefaultVectorIndexParams) {
    *segment_meta = new_segment_meta;
    return Status::OK();
  }

  auto field_with_default_index = std::make_shared<FieldSchema>(*field);
  field_with_default_index->set_index_params(DefaultVectorIndexParams);

  auto output = allocate_vector_index_path(column, false);
  if (!output) {
    return output.error();
  }
  const auto &[block_id, index_file_path] = *output;

  // Guard declared before indexer so the handle closes before removing
  // index_file_path on any early error return.
  UnpublishedArtifactGuard artifact_guard;
  if (!candidate) {
    artifact_guard.add_file(index_file_path);
  }
  auto indexer =
      merge_vector_indexer(index_file_path, *field_with_default_index,
                           vector_indexers_[column], 1, nullptr);
  if (!indexer) {
    return indexer.error();
  }
  if (candidate) {
    *candidate =
        version_manager_->fts_retirement()->track(index_file_path, false, true);
    auto status = (*indexer)->close();
    CHECK_RETURN_STATUS(status);
    status = DurableFile::SyncPath(index_file_path);
    CHECK_RETURN_STATUS(status);
  }
  // The new Flat block replaces both raw and quantized source indexes.
  // Retaining either old block would make the committed manifest reference
  // a file removed by reload_vector_index().
  new_segment_meta->remove_vector_persisted_block(column);

  BlockMeta block;
  block.set_id(block_id);
  block.set_type(BlockType::VECTOR_INDEX);
  block.set_columns({column});
  block.set_min_doc_id(meta()->min_doc_id());
  block.set_max_doc_id(meta()->max_doc_id());
  block.set_doc_count(meta()->doc_count());
  new_segment_meta->add_persisted_block(block);

  if (!candidate) {
    (*vector_indexers)[column] = std::move(*indexer);
  }
  *segment_meta = std::move(new_segment_meta);
  artifact_guard.release_to(unpublished_artifacts);

  return Status::OK();
}

Result<std::vector<fts::FtsFileOwner::Pointer>>
SegmentImpl::prepare_index_retirement(const SegmentMeta &replacement) {
  std::unique_lock lock(seg_mtx_);
  if (replacement.id() != id() || !version_manager_) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid index retirement replacement"));
  }
  std::vector<fts::FtsFileOwner::Pointer> retired;
  for (const auto &block : segment_meta_->persisted_blocks()) {
    const bool directory = block.type() == BlockType::SCALAR_INDEX;
    std::string path;
    if (directory) {
      path = ScalarIndexDirectory::ForBlock(seg_path_, block).root;
    } else if (block.type() == BlockType::VECTOR_INDEX ||
               block.type() == BlockType::VECTOR_INDEX_QUANTIZE) {
      if (block.columns().size() != 1) {
        return tl::make_unexpected(
            Status::InternalError("Invalid vector block columns"));
      }
      path = block.type() == BlockType::VECTOR_INDEX
                 ? FileHelper::MakeVectorIndexPath(
                       seg_path_, block.columns()[0], block.id())
                 : FileHelper::MakeQuantizeVectorIndexPath(
                       seg_path_, block.columns()[0], block.id());
    } else {
      continue;
    }
    auto &owner = index_file_owners_[path];
    if (!owner) {
      // Segments sealed in this process also pin unchanged dependencies.
      owner = version_manager_->fts_retirement()->track(path, directory, false);
    }
    if (directory && invert_indexers_) {
      invert_indexers_->pin_directory(owner);
    }
    const auto &blocks = replacement.persisted_blocks();
    const bool retained =
        std::any_of(blocks.begin(), blocks.end(), [&](const BlockMeta &next) {
          return next.type() == block.type() && next.id() == block.id() &&
                 (directory ? next.managed_scalar_directory_ ==
                                  block.managed_scalar_directory_
                            : next.columns() == block.columns());
        });
    if (!retained) {
      retired.push_back(owner);
    }
  }
  return retired;
}

Status SegmentImpl::reload_vector_index(
    const CollectionSchema &schema, const SegmentMeta::Ptr &new_segment_meta,
    const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        &vector_indexers,
    const std::unordered_map<std::string, VectorColumnIndexer::Ptr>
        &quant_vector_indexers) {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  if (freezing_) {
    return Status::NotSupported("Segment is being dumped.");
  }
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

namespace {
Status SyncDirectoryTree(const std::filesystem::path &directory) {
  // Copied RocksDB files need their own durability boundary. Sync every file
  // with all mutable handles closed, then directories from children to parent.
  std::error_code error;
  Status status;
  std::vector<std::filesystem::path> directories{directory};
  std::filesystem::recursive_directory_iterator it(directory, error), end;
  while (!error && it != end) {
    const auto type = it->symlink_status(error);
    if (error) {
      break;
    }
    if (std::filesystem::is_directory(type)) {
      directories.push_back(it->path());
    } else if (std::filesystem::is_regular_file(type)) {
      status = DurableFile::SyncPath(it->path().u8string());
      CHECK_RETURN_STATUS(status);
    } else {
      return Status::NotSupported("Unexpected index dependency type");
    }
    it.increment(error);
  }
  if (error) {
    return Status::InternalError("Cannot enumerate index dependencies: ",
                                 error.message());
  }
  for (auto dir = directories.rbegin(); dir != directories.rend(); ++dir) {
    status = DurableFile::SyncDirectory(dir->u8string());
    CHECK_RETURN_STATUS(status);
  }
  return Status::OK();
}

Status CopyScalarSnapshot(const InvertedIndexer::Ptr &indexer,
                          const std::string &destination,
                          const BlockMeta &block) {
  auto directory = ScalarIndexDirectory::ForBlock(destination, block);
  auto status = directory.reserve();
  CHECK_RETURN_STATUS(status);
  return indexer->create_snapshot(directory.db);
}
}  // namespace

Result<ScalarIndexDirectory> SegmentImpl::allocate_scalar_directory(
    BlockMeta *block, fts::FtsFileOwner::Pointer *candidate) {
  block->set_type(BlockType::SCALAR_INDEX);
  block->managed_scalar_directory_ = candidate != nullptr;
  auto output = allocate_index_path([&](BlockID id) {
    block->set_id(id);
    return ScalarIndexDirectory::ForBlock(seg_path_, *block).root;
  });
  if (!output) {
    return tl::make_unexpected(output.error());
  }
  auto directory = ScalarIndexDirectory::ForBlock(seg_path_, *block);
  auto status = directory.reserve();
  CHECK_RETURN_STATUS_EXPECTED(status);
  if (candidate) {
    *candidate =
        version_manager_->fts_retirement()->track(directory.root, true, true);
  }
  return directory;
}

Status SegmentImpl::create_scalar_index(
    const std::vector<std::string> &columns,
    const IndexParams::Ptr &index_params, SegmentMeta::Ptr *segment_meta,
    InvertedIndexer::Ptr *scalar_indexer, fts::FtsFileOwner::Pointer *candidate,
    UnpublishedArtifactGuard *unpublished_artifacts) {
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
  BlockMeta block;
  auto directory = allocate_scalar_directory(&block, candidate);
  if (!directory) {
    return directory.error();
  }
  const auto &new_invert_index_path = directory->db;

  UnpublishedArtifactGuard artifact_guard;
  Status s;
  InvertedIndexer::Ptr new_scalar_indexer{nullptr};
  if (invert_indexers_) {
    if (!candidate) {
      artifact_guard.track_new_directory(new_invert_index_path);
    }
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
    if (!candidate) {
      artifact_guard.track_new_directory(new_invert_index_path);
    }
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
      if (batch.status().IsOutOfMemory()) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      "reader next failed: " + batch.status().message());
      }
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

  block.set_columns(field_names);
  new_segment_meta->add_persisted_block(block);

  *segment_meta = new_segment_meta;
  if (candidate) {
    // Close the private mutable DB before syncing it and opening the
    // read-only replacement. Only the file owner crosses the commit.
    new_scalar_indexer.reset();
    return SyncDirectoryTree(ailego::FileHelper::PathFromUtf8(directory->root));
  }
  *scalar_indexer = std::move(new_scalar_indexer);
  artifact_guard.release_to(unpublished_artifacts);

  return Status::OK();
}

Status SegmentImpl::drop_scalar_index(
    const std::vector<std::string> &columns, SegmentMeta::Ptr *segment_meta,
    InvertedIndexer::Ptr *scalar_indexer, fts::FtsFileOwner::Pointer *candidate,
    UnpublishedArtifactGuard *unpublished_artifacts) {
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
  BlockMeta block;
  auto directory = allocate_scalar_directory(&block, candidate);
  if (!directory) {
    return directory.error();
  }
  const auto &new_invert_index_path = directory->db;
  UnpublishedArtifactGuard artifact_guard;
  if (!candidate) {
    artifact_guard.track_new_directory(new_invert_index_path);
  }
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

  // Retained fields are usually already sealed. Persist the metadata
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

  block.set_columns(field_names);

  new_segment_meta->add_persisted_block(block);

  *segment_meta = new_segment_meta;
  if (candidate) {
    // Close the private mutable DB before syncing it and opening the
    // read-only replacement. Only the file owner crosses the commit.
    new_scalar_indexer.reset();
    return SyncDirectoryTree(ailego::FileHelper::PathFromUtf8(directory->root));
  }
  *scalar_indexer = std::move(new_scalar_indexer);
  artifact_guard.release_to(unpublished_artifacts);

  return Status::OK();
}

Status SegmentImpl::reload_scalar_index(
    const CollectionSchema &schema, const SegmentMeta::Ptr &segment_meta,
    const InvertedIndexer::Ptr &scalar_indexer) {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  if (freezing_) {
    return Status::NotSupported("Segment is being dumped.");
  }
  collection_schema_ = std::make_shared<CollectionSchema>(schema);
  invalidate_fetch_projection();
  auto previous_metadata = std::exchange(segment_meta_, segment_meta);
  // Block offsets must match the new meta on every return below.
  fresh_persist_block_offset();
  // Never aborts the reload: the indexer below must still be installed.
  publish_persisted_read_state();

  if (invert_indexers_ == scalar_indexer) {
    return Status::OK();
  }

  if (invert_indexers_) {
    std::string old_dir = invert_indexers_->working_dir();
    for (const auto &block : previous_metadata->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR_INDEX) {
        old_dir = ScalarIndexDirectory::ForBlock(seg_path_, block).root;
        break;
      }
    }
    invert_indexers_ = scalar_indexer;
    FileHelper::RemoveDirectory(old_dir);
  } else {
    invert_indexers_ = scalar_indexer;
  }
  return Status::OK();
}

Status SegmentImpl::dump(DumpMode mode) {
  FtsIndexer::Ptr fts_to_seal;
  {
    // Exclusive: flush() below resets memory_store_ and rewrites
    // persist_stores_, the block metadata and the indexer maps. Lock order
    // matches Insert (the caller already holds the collection's exclusive
    // write_mtx_).
    std::lock_guard<std::shared_mutex> lock(seg_mtx_);

    if (frozen_ || freezing_) {
      return Status::NotSupported("Segment has been dumped.");
    }

    auto s = flush_unsafe();
    CHECK_RETURN_STATUS(s);

    if (mode == DumpMode::kSealAll && invert_indexers_) {
      s = invert_indexers_->seal();
      CHECK_RETURN_STATUS(s);
    }

    if (!has_fts_ || !fts_indexer_) {
      frozen_ = true;
      return Status::OK();
    }

    // Only set freezing_ right before releasing seg_mtx_ for FTS sealing:
    // exclusive seg_mtx_ already serializes everything above, so an exception
    // in flush_unsafe() or invert_indexers_->seal() cannot leave freezing_ set.
    fts_to_seal = fts_indexer_;
    freezing_ = true;
  }

  // Seal FTS indexers outside seg_mtx_: FtsColumnIndexer::reset_side_cfs()
  // waits for active Roaring TermDocIterators (cf_counter_ == 0), whose
  // filter callbacks (e.g. DocFilter::is_matched_by_forward_filter() when
  // invert_to_forward_scan_ratio == 0) may acquire shared seg_mtx_ via
  // Segment::fetch(). freezing_ remains true so mutators cannot write to this
  // segment while sealing is in progress.
  bool finished = false;
  auto reset_freezing = ailego::ScopeGuard::Make([&]() {
    if (!finished) {
      std::lock_guard<std::shared_mutex> lock(seg_mtx_);
      freezing_ = false;
    }
  });

  auto s = dump_fts_indexers(fts_to_seal);

  {
    std::lock_guard<std::shared_mutex> lock(seg_mtx_);
    freezing_ = false;
    finished = true;
    CHECK_RETURN_STATUS(s);
    if (closed_) {
      return Status::NotSupported("Segment is closed.");
    }
    frozen_ = true;
  }

  return Status::OK();
}

Status SegmentImpl::prepare_scalar_seal(PreparedFtsSeal *prepared) {
  if (!invert_indexers_) {
    return Status::OK();
  }
  auto &blocks = prepared->metadata->persisted_blocks();
  auto block = std::find_if(blocks.begin(), blocks.end(), [](const auto &b) {
    return b.type() == BlockType::SCALAR_INDEX;
  });
  if (block == blocks.end()) {
    return Status::InternalError("Missing scalar index block at seal");
  }
  auto source_directory = ScalarIndexDirectory::ForBlock(seg_path_, *block);
  fts::FtsFileOwner::Pointer candidate;
  auto directory = allocate_scalar_directory(&*block, &candidate);
  if (!directory) {
    return directory.error();
  }
  // Sealing writes the range statistics and makes every column read-only.
  // The committed writing generation must still accept rows on an abort.
  auto status = invert_indexers_->create_snapshot(directory->db);
  CHECK_RETURN_STATUS(status);
  std::vector<FieldSchema> fields;
  for (const auto &field : collection_schema_->invert_fields()) {
    fields.push_back(*field);
  }
  {
    auto writer = InvertedIndexer::CreateAndOpen(collection_schema_->name(),
                                                 directory->db, false, fields,
                                                 false, &status);
    CHECK_RETURN_STATUS(status);
    status = writer->seal();
    CHECK_RETURN_STATUS(status);
  }
  status = SyncDirectoryTree(ailego::FileHelper::PathFromUtf8(directory->root));
  CHECK_RETURN_STATUS(status);
  std::error_code error;
  auto bytes = fts::FtsFileOwner::DirectoryBytes(
      ailego::FileHelper::PathFromUtf8(directory->root), error);
  if (error) {
    return Status::InternalError("Cannot measure scalar candidate: ",
                                 error.message());
  }
  auto source_bytes = fts::FtsFileOwner::DirectoryBytes(
      ailego::FileHelper::PathFromUtf8(source_directory.root), error);
  if (error) {
    return Status::InternalError("Cannot measure scalar source: ",
                                 error.message());
  }
  candidate->register_bytes(bytes);
  status = DurableFile::SyncDirectory(seg_path_);
  CHECK_RETURN_STATUS(status);
  auto reader = InvertedIndexer::CreateAndOpen(
      collection_schema_->name(), directory->db, false, fields, true, &status);
  CHECK_RETURN_STATUS(status);
  reader->pin_directory(candidate);
  auto source = version_manager_->fts_retirement()->track(source_directory.root,
                                                          true, false);
  invert_indexers_->pin_directory(source);
  prepared->scalar.emplace(PreparedFtsSeal::ScalarSeal{
      std::move(candidate), std::move(source), std::move(reader), source_bytes,
      std::move(source_directory.root)});
  return Status::OK();
}

Result<Segment::PreparedFtsSeal> SegmentImpl::prepare_fts_seal(
    const DurableFile::Hook &hook) {
  // Drain discarded candidates after their native readers and the segment
  // lock have been released, including failures in the second index.
  AILEGO_DEFER([&] {
    if (version_manager_) {
      version_manager_->fts_retirement()->retry();
    }
  });
  std::lock_guard lock(seg_mtx_);
  if (frozen_ || options_.read_only_ || !version_manager_) {
    return tl::make_unexpected(
        Status::FailedPrecondition("FTS seal requires a writable segment"));
  }
  auto status = flush_checkpoint(true, hook);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  auto metadata = std::make_shared<SegmentMeta>(*segment_meta_);
  metadata->remove_writing_forward_block();
  PreparedFtsSeal result{metadata, nullptr};
  if (!fts_indexer_ && !writing_fts_) {
    // Explicit authority survives dropping the last FTS field. Subsequent
    // non-FTS writer switches retain the same checkpoint/commit protocol.
    status = prepare_scalar_seal(&result);
    CHECK_RETURN_STATUS_EXPECTED(status);
    return result;
  }
  for (auto &block : metadata->persisted_blocks()) {
    if (block.type() != BlockType::FTS_INDEX) {
      continue;
    }
    block.set_doc_count(doc_ids_.size());
    block.set_min_doc_id(metadata->min_doc_id());
    block.set_max_doc_id(metadata->max_doc_id());
    std::vector<std::string> columns;
    for (const auto &field : collection_schema_->fts_fields()) {
      columns.push_back(field->name());
    }
    block.set_columns(columns);
    block.fts_writing_.reset();
    FtsIndexer::CustomTarget target{seg_path_, id(), block,
                                    options_.enable_mmap_};
    auto prepared = writing_fts_
                        ? writing_fts_->seal(target, hook)
                        : fts_indexer_->prepare_custom(
                              target, collection_schema_->fts_fields(),
                              version_manager_->fts_retirement(), hook);
    if (!prepared) {
      return tl::make_unexpected(prepared.error());
    }
    block = *(*prepared)->custom_block();
    fts::FtsFileOwner::Pointer wal;
    if (const auto *root = segment_meta_->writing_fts_checkpoint();
        root && wal_file_) {
      wal = version_manager_->fts_retirement()->track(
          FileHelper::MakeWalEpochPath(seg_path_, root->wal_epoch), false,
          false);
      wal->register_bytes(wal_file_->size_bytes());
    }
    result.indexer = std::move(*prepared);
    result.retired_wal = std::move(wal);
    status = prepare_scalar_seal(&result);
    CHECK_RETURN_STATUS_EXPECTED(status);
    return result;
  }
  return tl::make_unexpected(Status::InternalError("Missing source FTS block"));
}

Status SegmentImpl::drain_fts_before_switch(PublicationLock &publication) {
  if (!writing_fts_) {
    return Status::OK();
  }
  publication.unlock();
  AILEGO_DEFER([&] { publication.lock(); });
  return writing_fts_->flush();
}

Status SegmentImpl::checkpoint_for_fts(const DurableFile::Hook &hook) {
  std::lock_guard lock(seg_mtx_);
  if (frozen_ || options_.read_only_ ||
      !segment_meta_->has_writing_forward_block()) {
    return sync_checkpoint(UINT32_MAX, true, hook);
  }
  return flush_checkpoint(true, hook);
}

Result<fts::FtsFieldSource::Ptr> SegmentImpl::open_fts_source(
    const std::string &field_name,
    const std::shared_ptr<fts::FtsSpoolWorkspace> &workspace) const {
  FtsIndexer::Ptr indexer;
  uint64_t rows = 0;
  {
    std::shared_lock lock(seg_mtx_);
    if ((!frozen_ && segment_meta_->has_writing_forward_block()) ||
        !fts_indexer_) {
      return tl::make_unexpected(Status::FailedPrecondition(
          "FTS export requires an immutable source"));
    }
    indexer = fts_indexer_;
    rows = doc_ids_.size();
  }
  if (indexer->custom_block()) {
    return indexer->open_source(field_name, rows, {}, workspace);
  }
  // GLOBAL_DOC_ID ensures every forward row group participates. Presence is
  // consumed synchronously during export; only one existing Arrow batch is
  // retained and no text is copied or re-tokenized.
  auto reader = scan({GLOBAL_DOC_ID, field_name});
  if (!reader) {
    return tl::make_unexpected(
        Status::InternalError("Cannot scan FTS presence"));
  }
  std::shared_ptr<arrow::Array> column;
  int64_t row = 0;
  return indexer->open_source(
      field_name, rows,
      [&]() -> Result<std::optional<bool>> {
        while (!column || row == column->length()) {
          auto next = reader->Next();
          if (!next.ok()) {
            return tl::make_unexpected(Status{
                StatusCode::UNAVAILABLE,
                "Cannot read FTS presence: " + next.status().ToString()});
          }
          const auto &batch = *next;
          if (!batch) {
            return std::optional<bool>{};
          }
          const auto ordinal = batch->schema()->GetFieldIndex(field_name);
          if (ordinal < 0 ||
              batch->column(ordinal)->type_id() != arrow::Type::STRING) {
            return tl::make_unexpected(
                Status::InternalError("Invalid FTS forward presence column"));
          }
          column = batch->column(ordinal);
          row = 0;
        }
        return std::optional<bool>{!column->IsNull(row++)};
      },
      workspace);
}

Result<Segment::PreparedFtsSeal> SegmentImpl::prepare_fts_rewrite(
    const DurableFile::Hook &hook, const std::atomic<bool> *stop_flag) {
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return tl::make_unexpected(Status::Cancelled());
  }
  SegmentMeta::Ptr metadata;
  FieldSchemaPtrList fields;
  uint64_t rows;
  {
    std::shared_lock lock(seg_mtx_);
    if ((!frozen_ && segment_meta_->has_writing_forward_block()) ||
        !fts_indexer_ || !version_manager_) {
      return tl::make_unexpected(Status::FailedPrecondition(
          "FTS rewrite requires an immutable source"));
    }
    metadata = std::make_shared<SegmentMeta>(*segment_meta_);
    fields = collection_schema_->fts_fields();
    rows = doc_ids_.size();
  }
  std::vector<std::string> columns;
  for (const auto &field : fields) {
    columns.push_back(field->name());
  }
  if (rows > UINT32_MAX) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS rewrite row domain exceeds v1 limit"));
  }
  auto block_id = try_allocate_block_id();
  if (!block_id) {
    return tl::make_unexpected(block_id.error());
  }
  BlockMeta block{*block_id,
                  BlockType::FTS_INDEX,
                  metadata->min_doc_id(),
                  metadata->max_doc_id(),
                  static_cast<uint32_t>(rows),
                  columns};
  auto prepared = FtsIndexer::PrepareMerged(
      {seg_path_, id(), block, options_.enable_mmap_}, fields, 1,
      [&](size_t, const FieldSchema::Ptr &field, const auto &workspace) {
        return open_fts_source(field->name(), workspace);
      },
      {}, fts::FtsMergePolicy::kRewrite, version_manager_->fts_retirement(),
      hook, UINT64_C(4) << 30, stop_flag);
  if (!prepared) {
    return tl::make_unexpected(prepared.error());
  }
  metadata->remove_writing_forward_block();
  metadata->remove_fts_index_block();
  metadata->add_persisted_block(*(*prepared)->custom_block());
  return PreparedFtsSeal{std::move(metadata), std::move(*prepared)};
}

void SegmentImpl::publish_fts_seal(PreparedFtsSeal prepared) {
  std::lock_guard lock(seg_mtx_);
  // All allocating/opening/verification work belongs to preparation. The
  // caller has durably committed exactly this metadata under write exclusion.
  prepared.preserve_files();
  if (prepared.scalar) {
    prepared.scalar->source->register_bytes(prepared.scalar->source_bytes);
    prepared.scalar->source->retire();
    index_file_owners_.erase(prepared.scalar->source_directory);
    invert_indexers_ = std::move(prepared.scalar->reader);
  }
  auto retired = std::move(fts_indexer_);
  if (writing_fts_) {
    if (prepared.retired_wal) {
      wal_file_.reset();
      prepared.retired_wal->retire();
    }
    writing_fts_->retire_checkpoint();
    writing_fts_.reset();
  } else if (wal_file_) {
    wal_file_->remove();
    wal_file_.reset();
  }
  fts_indexer_ = std::move(prepared.indexer);
  segment_meta_ = std::move(prepared.metadata);
  frozen_ = true;
  publish_persisted_read_state();
  if (retired) {
    retired->retire_files();
  }
}

Result<Segment::ReuseDecision> SegmentImpl::prepare_for_reuse(
    std::atomic<bool> *stop_flag) {
  std::shared_lock lock(seg_mtx_);
  if (!frozen_ || segment_meta_->has_writing_forward_block()) {
    return tl::make_unexpected(
        Status::NotSupported("Cannot optimize an active writer"));
  }
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return tl::make_unexpected(Status::Cancelled());
  }

  if (invert_indexers_ && invert_indexers_->needs_rebuild()) {
    return ReuseDecision::kRebuild;
  }
  if (invert_indexers_ && invert_indexers_->can_seal_in_place()) {
    // Maintenance excludes DDL and close. Leave seg_mtx_ free for readers
    // while each column publishes its completed statistics and prefixes.
    auto indexer = invert_indexers_;
    lock.unlock();
    auto s = indexer->seal({}, stop_flag);
    CHECK_RETURN_STATUS_EXPECTED(s);
    lock.lock();
  }

  // A persisted segment reopened after an interrupted seal is read-only.
  // Missing seal markers there require a rebuild even for a single segment.
  for (const auto &field : collection_schema_->invert_fields()) {
    // We already hold seg_mtx_, which get_scalar_indexer() also acquires.
    auto indexer =
        invert_indexers_ ? (*invert_indexers_)[field->name()] : nullptr;
    if (!indexer || !indexer->is_sealed()) {
      return ReuseDecision::kRebuild;
    }
  }
  return ReuseDecision::kReuse;
}

void SegmentImpl::remove_writing_forward_block() {
  // dump() has released seg_mtx_ by the time the collection switches
  // writers. Readers must see the metadata and read state change together.
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  segment_meta_->remove_writing_forward_block();
  reserved_next_writing_block_id_.reset();
  publish_persisted_read_state();
}

Status SegmentImpl::flush() {
  std::lock_guard<std::shared_mutex> lock(seg_mtx_);
  if (freezing_) {
    return Status::NotSupported("Segment is being dumped.");
  }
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

Status SegmentImpl::flush_unsafe() {
  return flush_checkpoint(version_manager_ &&
                          version_manager_->uses_commit_record());
}

// A crash before the first explicit manifest may leave candidate epochs next
// to the legacy WAL. The writer lock protects selection and exclusive create.
static Result<uint64_t> NextWalEpoch(const std::string &dir, uint64_t current) {
  while (current != UINT64_MAX) {
    ++current;
    if (!FileHelper::FileExists(FileHelper::MakeWalEpochPath(dir, current))) {
      return current;
    }
  }
  return tl::make_unexpected(
      Status{StatusCode::RESOURCE_EXHAUSTED, "WAL epoch space exhausted"});
}

Status SegmentImpl::flush_checkpoint(bool durable,
                                     const DurableFile::Hook &hook) {
  // The caller holds seg_mtx_ exclusively across the checkpoint.
  CHECK_SEGMENT_READONLY_RETURN_STATUS;
  if (version_manager_ && version_manager_->requires_recovery()) {
    return Status::FailedPrecondition(
        "Uncertain manifest commit; reopen required");
  }
  if (frozen_) {
    return Status::OK();
  }

  if (retired_wal_) {
    CHECK_RETURN_STATUS(remove_retired_wal());
  }
  if (wal_file_ == nullptr || !wal_file_->has_record()) {
    if (durable) {
      auto status = flush_checkpoint_indexes();
      CHECK_RETURN_STATUS(status);
      status = sync_checkpoint(UINT32_MAX, false, hook);
      if (status.ok()) {
        synced_block_count_ = segment_meta_->persisted_blocks().size();
      }
      return status;
    }
    return Status::OK();
  }

  const auto *root = segment_meta_->writing_fts_checkpoint();
  const uint64_t epoch = root ? root->wal_epoch : 0;
  bool committed = false;
  // Early returns from an insert-triggered checkpoint have no outer flush
  // maintenance pass. Close native handles and release candidate owners first.
  AILEGO_DEFER([&] {
    if (version_manager_) {
      version_manager_->fts_retirement()->retry();
    }
  });
  std::optional<FtsWritingDescriptor> next_checkpoint;
  fts::FtsFileOwner::Pointer next_owner, old_owner, delete_candidate;
  WalFilePtr next_wal;
  if (epoch) {
    if (!writing_fts_) {
      return Status::FailedPrecondition(
          "FTS run checkpoint requires a writing index");
    }
    auto next = NextWalEpoch(seg_path_, epoch);
    if (!next) {
      return next.error();
    }
    const auto path = FileHelper::MakeWalEpochPath(seg_path_, *next);
    WalOptions options;
    options.sync_interval_ms = options_.wal_sync_interval_ms_;
    options.epoch = *next;
    options.create_new = true;
    if (WalFile::CreateAndOpen(path, options, &next_wal) != 0) {
      return Status::InternalError("Cannot create successor WAL epoch");
    }
    next_owner = version_manager_->fts_retirement()->track(path, false, true);
    if (next_wal->flush() != 0) {
      return Status::InternalError("Cannot sync successor WAL epoch");
    }
    // Run encoding retains its source rows on failure. Complete it while the
    // current forward block, WAL and manifest still support reads and retries.
    auto prepared = writing_fts_->checkpoint(*next);
    if (!prepared) {
      return prepared.error();
    }
    next_checkpoint = std::move(*prepared);
  }

  if (wal_file_) {
    if (wal_file_->flush() != 0) {
      LOG_ERROR("WAL flush failed: segment[%d]", id());
      return Status::InternalError("Failed to flush WAL: segment[", id(), "]");
    }
  }

  Status s;
  if (epoch) {
    // These stores already contain the WAL operations. Syncing them can be
    // retried with the same epoch, without advancing the forward writer.
    s = flush_checkpoint_indexes();
    CHECK_RETURN_STATUS(s);
  }

  uint32_t delete_snapshot_path_suffix = UINT32_MAX;
  if (delete_store_) {
    if (delete_store_->modified_since_last_flush()) {
      // A failed checkpoint may have left an uncommitted snapshot pinned.
      // Keep that name private until its last reader or cleanup retry releases
      // it.
      auto suffix = version_manager_->delete_snapshot_path_suffix();
      std::string delete_store_path;
      for (;;) {
        if (suffix >= UINT32_MAX - 1) {
          return {StatusCode::RESOURCE_EXHAUSTED,
                  "Delete snapshot IDs exhausted"};
        }
        delete_store_path =
            FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, ++suffix);
        std::error_code error;
        auto state = std::filesystem::symlink_status(
            ailego::FileHelper::PathFromUtf8(delete_store_path), error);
        if (state.type() == std::filesystem::file_type::not_found) {
          break;
        }
        if (error) {
          return Status::InternalError("Cannot inspect delete snapshot: ",
                                       error.message());
        }
        if (state.type() != std::filesystem::file_type::regular) {
          return Status::InternalError(
              "Cannot write delete snapshot to non-file path: ",
              delete_store_path);
        }
      }
      delete_snapshot_path_suffix = suffix;
      delete_candidate = version_manager_->fts_retirement()->track(
          delete_store_path, false, true);
      s = delete_store_->prepare_snapshot(delete_store_path);
      CHECK_RETURN_STATUS(s);
    }
  }

  const auto block = *segment_meta_->writing_forward_block();
  const bool has_forward_rows = memory_store_ && block.doc_count() != 0;
  // Arrow can write part of a record batch and vector backends can advance
  // during flush. Once such a writer starts, recover failures with the old
  // manifest and WAL — unless close(keep_batches=true) finished cleanly and
  // only opening the immutable reader failed before state publication.
  bool forward_writer_dirty = false;
  bool forward_switched = false;
  AILEGO_DEFER([&] {
    if (epoch && !committed && (forward_writer_dirty || forward_switched)) {
      version_manager_->mark_requires_recovery();
    }
  });
  if (!epoch || has_forward_rows) {
    forward_writer_dirty = has_forward_rows;
    if (memory_store_) {
      s = memory_store_->flush();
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
  }

  if (!epoch) {
    s = flush_checkpoint_indexes();
    CHECK_RETURN_STATUS(s);
  }

  // Keep batches readable until the persisted reader opens.
  BaseForwardStore::Ptr persist_store;
  if (has_forward_rows) {
    finishing_memory_block_ = true;
    s = memory_store_->close(/*keep_batches=*/true);
    CHECK_RETURN_STATUS(s);
    // The forward writer closed cleanly and batches remain readable in memory,
    // so an open-reader failure below can safely retry without losing rows.
    forward_writer_dirty = false;
    const auto file = FileHelper::MakeForwardBlockPath(path_, id(), block.id_,
                                                       !options_.enable_mmap_);
    if (hook) {
      s = hook(DurableFile::Stage::kOpenReader, file);
      CHECK_RETURN_STATUS(s);
    }
    if (options_.enable_mmap_) {
      persist_store = std::make_shared<MmapForwardStore>(file);
    } else {
      persist_store = std::make_shared<BufferPoolForwardStore>(file);
    }
    s = persist_store->open();
    CHECK_RETURN_STATUS(s);
  }

  // Failed writes can consume IDs too. Start replay at the same ID the
  // writer will use for the first row after this checkpoint.
  const auto next_doc_id = doc_id_allocator_.load();
  std::optional<BlockMeta> next_writing_block;
  if (has_forward_rows || next_doc_id != block.min_doc_id_) {
    if (!reserved_next_writing_block_id_) {
      auto block_id_res = try_allocate_block_id();
      if (!block_id_res.has_value()) {
        return block_id_res.error();
      }
      reserved_next_writing_block_id_ = block_id_res.value();
    }
    next_writing_block.emplace(*reserved_next_writing_block_id_,
                               BlockType::SCALAR, next_doc_id, 0, 0,
                               block.columns_);
  }

  if (has_forward_rows) {
    // Stage all allocations before releasing memory_store_ so an exception
    // leaves pending batches readable and retryable.
    s = finish_memory_components(std::move(persist_store), next_writing_block);
    CHECK_RETURN_STATUS(s);
    forward_switched = true;
  } else if (next_writing_block) {
    segment_meta_->set_writing_forward_block(std::move(*next_writing_block));
  }
  finishing_memory_block_ = false;

  if (next_writing_block) {
    reserved_next_writing_block_id_.reset();
  }

  // Files referenced by a custom-format checkpoint must be durable before
  // its manifest can make WAL cleanup safe. FileDumper/Arrow close is not
  // fsync.
  if (epoch) {
    old_owner = version_manager_->fts_retirement()->track(
        FileHelper::MakeWalEpochPath(seg_path_, epoch), false, false);
  }
  if (durable || epoch) {
    s = sync_checkpoint(delete_snapshot_path_suffix, false, hook);
    CHECK_RETURN_STATUS(s);
  }

  // Flush the new version before acknowledging the bitmap or retiring the WAL.
  s = update_version(delete_snapshot_path_suffix, std::move(next_checkpoint));
  if (!s.ok()) {
    if (delete_candidate && version_manager_->requires_recovery()) {
      delete_candidate->preserve();
    }
    if (epoch && version_manager_->requires_recovery()) {
      // The new authority may already have been renamed.
      next_owner->preserve();
      preserve_fts_checkpoint();
    }
    return s;
  }
  committed = true;
  if (durable || epoch) {
    synced_block_count_ = segment_meta_->persisted_blocks().size();
  }
  if (delete_snapshot_path_suffix != UINT32_MAX) {
    delete_store_->checkpoint_committed();
  }

  // clear WAL file
  if (epoch) {
    publish_fts_checkpoint();
    next_owner->preserve();
    old_owner->register_bytes(wal_file_->size_bytes());
    wal_file_ = std::move(next_wal);
    wal_sequence_ = 0;
    old_owner->retire();
  } else if (wal_file_) {
    retired_wal_ = std::move(wal_file_);
    return remove_retired_wal();
  }

  // Version publication retires the previous deletion snapshot. Its final
  // metadata owner controls removal, including before custom authority starts.

  return Status::OK();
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

  // Release mapped files now. Retired inputs outlive the publish lock.
  return close(/*retiring=*/true);
}

Status SegmentImpl::cleanup() {
  if (directory_owner_) {
    directory_owner_->retire();
    directory_owner_.reset();
    return Status::OK();
  }
  auto seg_path = FileHelper::MakeSegmentPath(path_, segment_meta_->id());
  if (!FileHelper::RemoveDirectory(seg_path)) {
    return Status::InternalError(
        "Failed to remove destroyed segment directory: ", seg_path,
        ", error: ", ailego::FileHelper::GetLastErrorString());
  }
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

arrow::Result<TablePtr> SegmentImpl::fetch_perf(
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
  const auto row_count = segment_meta_->doc_count();
  for (const auto segment_doc_id : segment_doc_ids) {
    if (segment_doc_id < 0 ||
        static_cast<uint64_t>(segment_doc_id) >= row_count) {
      LOG_ERROR("Segment doc ID %d is out of bounds", segment_doc_id);
      return arrow::Status::IndexError("Segment doc ID out of bounds");
    }

    auto it = std::upper_bound(chunk_offsets.begin(), chunk_offsets.end(),
                               segment_doc_id);
    if (it == chunk_offsets.begin() || it == chunk_offsets.end()) {
      LOG_ERROR("Segment doc ID %d is out of chunk bounds", segment_doc_id);
      return arrow::Status::IndexError("Segment doc ID outside chunk bounds");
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
      return status;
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
      return s;
    }
    std::shared_ptr<arrow::Array> array;
    s = builder.Finish(&array);
    if (!s.ok()) {
      LOG_ERROR("Failed to finish builder: %s", s.message().c_str());
      return s;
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

arrow::Result<TablePtr> SegmentImpl::fetch_shared_block(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &result_schema,
    const std::vector<int> &segment_doc_ids,
    bool allow_copy_oom_stream_retry) const {
  if (columns.empty() || segment_doc_ids.empty()) return TablePtr(nullptr);
  size_t row_id_column = columns.size();
  for (size_t i = 0; i < columns.size(); ++i) {
    if (std::find(columns.begin(), columns.begin() + i, columns[i]) !=
        columns.begin() + i) {
      return TablePtr(nullptr);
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
    if (physical_columns.empty()) return TablePtr(nullptr);
  }
  const auto &stored_columns = has_row_id ? physical_columns : columns;

  const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
  const auto &offsets = get_persist_block_offsets(BlockType::SCALAR);
  LOG_DEBUG("Fetch shared block layout scan across %zu blocks", blocks.size());
  if (blocks.size() != offsets.size() ||
      blocks.size() != persist_stores_.size()) {
    return TablePtr(nullptr);
  }
  // All selected columns must have the same contiguous block layout. Map
  // each requested row once, rather than rebuilding a row/column map.
  int64_t persisted_rows = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (offsets[i] != persisted_rows) return TablePtr(nullptr);
    for (const auto &column : stored_columns) {
      if (!blocks[i].contain_column(column)) return TablePtr(nullptr);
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
      if (!block.contain_column(column)) return TablePtr(nullptr);
    }
    begin = persisted_rows;
    end = begin + block.doc_count_;
    store = memory_store_.get();
  }
  if (!store) return TablePtr(nullptr);

  arrow::MemoryPool *row_id_pool = !options_.enable_mmap_
                                       ? detail::parquet_memory_pool()
                                       : arrow::default_memory_pool();
  auto finish =
      [&](arrow::ChunkedArrayVector arrays) -> arrow::Result<TablePtr> {
    if (has_row_id) {
      // The synthetic ID is segment-local, even for a single persisted block.
      arrow::UInt64Builder builder(row_id_pool);
      ARROW_RETURN_NOT_OK(builder.Reserve(segment_doc_ids.size()));
      for (int row : segment_doc_ids) builder.UnsafeAppend(row);
      auto ids = builder.Finish();
      if (!ids.ok()) return ids.status();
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
  auto finish_gather = [&](const TablePtr &table) -> arrow::Result<TablePtr> {
    if (!matches(table, segment_doc_ids.size())) return TablePtr(nullptr);
    for (const auto &array : table->columns()) {
      if (array->num_chunks() != 1 || array->length() != table->num_rows())
        return TablePtr(nullptr);
    }
    auto arrays = table->columns();
    if (has_row_id) arrays.insert(arrays.begin() + row_id_column, nullptr);
    return finish(std::move(arrays));
  };

  if (std::all_of(segment_doc_ids.begin(), segment_doc_ids.end(),
                  [&](int row) { return row >= begin && row < end; })) {
    arrow::Result<TablePtr> gathered;
    if (begin == 0) {
      gathered = fetch_store_result(store, stored_columns, segment_doc_ids,
                                    allow_copy_oom_stream_retry);
    } else {
      std::vector<int> rows;
      rows.reserve(segment_doc_ids.size());
      for (int row : segment_doc_ids)
        rows.push_back(static_cast<int>(row - begin));
      gathered = fetch_store_result(store, stored_columns, rows,
                                    allow_copy_oom_stream_retry);
    }
    ARROW_RETURN_NOT_OK(gathered.status());
    return finish_gather(*gathered);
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
    if (row < 0) return TablePtr(nullptr);
    size_t index;
    int64_t block_begin;
    if (row < persisted_rows) {
      auto it = std::upper_bound(offsets.begin(), offsets.end(), row);
      index = it - offsets.begin() - 1;
      block_begin = offsets[index];
    } else {
      if (!segment_meta_->has_writing_forward_block() || !memory_store_) {
        return TablePtr(nullptr);
      }
      const auto &block = segment_meta_->writing_forward_block().value();
      if (row >= persisted_rows + block.doc_count_) return TablePtr(nullptr);
      for (const auto &column : stored_columns) {
        if (!block.contain_column(column)) return TablePtr(nullptr);
      }
      index = blocks.size();
      block_begin = persisted_rows;
    }
    auto &group = groups[index];
    if (group.rows.empty()) {
      group.store = index == blocks.size() ? memory_store_.get()
                                           : persist_stores_[index].get();
      if (!group.store) return TablePtr(nullptr);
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
      ARROW_ASSIGN_OR_RAISE(
          auto table,
          BufferPoolForwardStore::fetch_blocks_result(
              stored_columns, requests, output, allow_copy_oom_stream_retry));
      return finish_gather(table);
    }
  }

  for (auto &entry : groups) {
    auto &group = entry.second;
    ARROW_ASSIGN_OR_RAISE(
        group.table, fetch_store_result(group.store, stored_columns, group.rows,
                                        allow_copy_oom_stream_retry));
    if (!matches(group.table, group.rows.size())) return TablePtr(nullptr);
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

arrow::Result<TablePtr> SegmentImpl::fetch_normal(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &result_schema,
    const std::vector<int> &segment_doc_ids,
    bool allow_copy_oom_stream_retry) const {
  ARROW_ASSIGN_OR_RAISE(
      auto shared, fetch_shared_block(columns, result_schema, segment_doc_ids,
                                      allow_copy_oom_stream_retry));
  if (shared) {
    return shared;
  }
  // Buffered mode accounts all staging Arrow buffers in parquet_memory_pool()
  // and avoids Arrow's GetScalar() heap string copies on multi-block /
  // reordered gathers. Mmap mode preserves its existing default_memory_pool()
  // path.
  const bool buffered_mode = !options_.enable_mmap_;
  arrow::MemoryPool *staging_pool = buffered_mode
                                        ? detail::parquet_memory_pool()
                                        : arrow::default_memory_pool();

  // Direct multi-file assembly: when add_column splits columns across sibling
  // files that each cover all requested rows in exact output order, combine
  // their already-materialized arrays directly with zero copying.
  const auto local_row_id_count =
      std::count(columns.begin(), columns.end(), LOCAL_ROW_ID);
  bool can_direct_assemble = local_row_id_count <= 1;
  std::vector<std::shared_ptr<arrow::ChunkedArray>> direct_columns(
      columns.size());
  size_t direct_filled = 0;
  const size_t expected_direct_cols =
      columns.size() - static_cast<size_t>(local_row_id_count);

  // Buffered array-slice gather state (avoids GetScalar heap string copies).
  struct ArraySliceRef {
    int output_row;
    size_t array_idx;
    int64_t local_row;
    bool operator<(const ArraySliceRef &other) const {
      return output_row < other.output_row;
    }
  };
  std::vector<std::vector<std::shared_ptr<arrow::Array>>> buffered_col_arrays(
      buffered_mode ? columns.size() : 0);
  std::vector<std::vector<ArraySliceRef>> buffered_col_refs(
      buffered_mode ? columns.size() : 0);

  // Mmap scalar gather state (unchanged).
  std::vector<std::vector<std::pair<int, std::shared_ptr<arrow::Scalar>>>>
      column_results(buffered_mode ? 0 : columns.size());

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
                meta()->id());
      return arrow::Status::ExecutionError("Segment doc ID not found");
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
      ARROW_ASSIGN_OR_RAISE(
          block_table,
          fetch_store_result(persist_stores_[block_index].get(), fetch_columns,
                             fetch_block_rows, allow_copy_oom_stream_retry));
    } else if (block_index == -1 && memory_store_) {
      ARROW_ASSIGN_OR_RAISE(block_table, memory_store_->fetch_result(
                                             fetch_columns, fetch_block_rows));
    }

    // Every request here was routed to a physical block. A failed or
    // incomplete read must not be materialized as a column of nulls.
    if (!block_table ||
        block_table->num_rows() !=
            static_cast<int64_t>(fetch_block_rows.size()) ||
        block_table->num_columns() != static_cast<int>(fetch_columns.size())) {
      return arrow::Status::ExecutionError("Incomplete block table read");
    }

    // Check whether this block covers every requested row in exact output order
    // for all of its fetched columns (common for both single-file and
    // post-add_column multi-file layouts on a single physical block).
    bool block_exact_order =
        can_direct_assemble &&
        block_table->num_rows() == static_cast<int64_t>(segment_doc_ids.size());
    if (block_exact_order) {
      const auto &first_rows = col_to_rows.at(fetch_columns[0]);
      block_exact_order = first_rows.size() == segment_doc_ids.size();
      for (size_t row = 0; block_exact_order && row < first_rows.size();
           ++row) {
        block_exact_order = first_rows[row].first == static_cast<int>(row);
      }
      for (const auto &entry : col_to_rows) {
        block_exact_order = block_exact_order && entry.second == first_rows;
      }
    }
    if (block_exact_order) {
      bool all_match = true;
      for (size_t i = 0; i < fetch_columns.size(); ++i) {
        const std::string &col = fetch_columns[i];
        auto col_it = std::find(columns.begin(), columns.end(), col);
        if (col_it == columns.end()) {
          all_match = false;
          break;
        }
        const size_t col_index = std::distance(columns.begin(), col_it);
        const auto &array = block_table->column(i);
        if (direct_columns[col_index] != nullptr || array->num_chunks() != 1 ||
            array->length() != block_table->num_rows() ||
            !array->type()->Equals(result_schema->field(col_index)->type())) {
          all_match = false;
          break;
        }
      }
      if (all_match) {
        for (size_t i = 0; i < fetch_columns.size(); ++i) {
          auto col_it =
              std::find(columns.begin(), columns.end(), fetch_columns[i]);
          const size_t col_index = std::distance(columns.begin(), col_it);
          direct_columns[col_index] = block_table->column(i);
          ++direct_filled;
        }
        continue;
      }
    }

    // Fall back from direct assembly: migrate any columns already collected
    // directly into the general gather buffers so no data is lost.
    auto append_block_column =
        [&](size_t col_index,
            const std::shared_ptr<arrow::ChunkedArray> &chunked,
            const std::vector<std::pair<int, int>> &row_map) -> arrow::Status {
      std::shared_ptr<arrow::Array> flat_array;
      if (chunked->num_chunks() == 1) {
        flat_array = chunked->chunk(0);
      } else {
        ARROW_ASSIGN_OR_RAISE(
            flat_array, arrow::Concatenate(chunked->chunks(), staging_pool));
      }
      if (buffered_mode) {
        auto &arrs = buffered_col_arrays[col_index];
        const size_t array_idx = arrs.size();
        arrs.push_back(std::move(flat_array));
        auto &refs = buffered_col_refs[col_index];
        refs.reserve(refs.size() + row_map.size());
        for (const auto &[output_row, local_row] : row_map) {
          refs.push_back({output_row, array_idx, local_row});
        }
      } else {
        for (const auto &[output_row, local_row] : row_map) {
          auto scalar_result = flat_array->GetScalar(local_row);
          if (!scalar_result.ok()) return scalar_result.status();
          column_results[col_index].emplace_back(
              output_row, std::move(scalar_result.ValueOrDie()));
        }
      }
      return arrow::Status::OK();
    };

    if (can_direct_assemble) {
      can_direct_assemble = false;
      if (direct_filled > 0) {
        std::vector<std::pair<int, int>> identity_map;
        identity_map.reserve(segment_doc_ids.size());
        for (size_t r = 0; r < segment_doc_ids.size(); ++r) {
          identity_map.emplace_back(static_cast<int>(r), static_cast<int>(r));
        }
        for (size_t c = 0; c < direct_columns.size(); ++c) {
          if (!direct_columns[c]) continue;
          ARROW_RETURN_NOT_OK(
              append_block_column(c, direct_columns[c], identity_map));
          direct_columns[c].reset();
        }
      }
    }

    // Fill results for this block.
    for (size_t i = 0; i < fetch_columns.size(); ++i) {
      const std::string &col = fetch_columns[i];
      auto col_it = std::find(columns.begin(), columns.end(), col);
      if (col_it == columns.end()) continue;
      size_t col_index = std::distance(columns.begin(), col_it);
      ARROW_RETURN_NOT_OK(append_block_column(col_index, block_table->column(i),
                                              output_to_result_index));
    }
  }

  // If every non-LOCAL_ROW_ID column was assembled directly across 1+ sibling
  // files, finish without any copying or scalar conversion.
  if (can_direct_assemble && direct_filled == expected_direct_cols) {
    if (local_row_id_count == 1) {
      arrow::UInt64Builder builder(staging_pool);
      auto status = builder.Reserve(segment_doc_ids.size());
      for (int row : segment_doc_ids) {
        if (!status.ok()) break;
        status = builder.Append(static_cast<uint64_t>(row));
      }
      std::shared_ptr<arrow::Array> array;
      if (status.ok()) status = builder.Finish(&array);
      if (!status.ok()) {
        LOG_ERROR("Build row IDs failed: %s", status.ToString().c_str());
        return status;
      }
      const auto pos = std::find(columns.begin(), columns.end(), LOCAL_ROW_ID);
      direct_columns[pos - columns.begin()] =
          std::make_shared<arrow::ChunkedArray>(std::move(array));
    }
    return arrow::Table::Make(result_schema, std::move(direct_columns),
                              segment_doc_ids.size());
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

    if (buffered_mode) {
      auto &refs = buffered_col_refs[col_index];
      std::sort(refs.begin(), refs.end());
      auto field_type =
          result_schema->field(static_cast<int>(col_index))->type();
      ARROW_ASSIGN_OR_RAISE(auto builder,
                            arrow::MakeBuilder(field_type, staging_pool));
      ARROW_RETURN_NOT_OK(builder->Reserve(segment_doc_ids.size()));

      const auto &src_arrays = buffered_col_arrays[col_index];
      std::vector<arrow::ArraySpan> spans;
      spans.reserve(src_arrays.size());
      for (const auto &arr : src_arrays) {
        spans.emplace_back(*arr->data());
      }

      auto it = refs.begin();
      for (int r = 0; r < static_cast<int>(segment_doc_ids.size()); ++r) {
        while (it != refs.end() && it->output_row < r) {
          ++it;
        }
        if (it != refs.end() && it->output_row == r) {
          ARROW_RETURN_NOT_OK(builder->AppendArraySlice(spans[it->array_idx],
                                                        it->local_row, 1));
        } else {
          ARROW_RETURN_NOT_OK(builder->AppendNull());
        }
      }
      ARROW_ASSIGN_OR_RAISE(result_arrays[col_index], builder->Finish());
      // Release source arrays for this column before building the next column.
      buffered_col_arrays[col_index].clear();
      refs.clear();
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

    auto status = ConvertScalarVectorToArrayByType(
        ordered_scalars, &result_arrays[col_index], staging_pool);
    if (!status.ok()) {
      LOG_ERROR("Failed to convert scalars to array for column '%s': %s",
                col.c_str(), status.message().c_str());
      return status;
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

    arrow::UInt64Builder builder(staging_pool);
    auto s = builder.AppendValues(values);
    if (!s.ok()) {
      LOG_ERROR("Failed to append values to builder: %s", s.message().c_str());
      return s;
    }
    std::shared_ptr<arrow::Array> array;
    s = builder.Finish(&array);
    if (!s.ok()) {
      LOG_ERROR("Failed to finish builder: %s", s.message().c_str());
      return s;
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

arrow::Result<TablePtr> SegmentImpl::fetch(
    const std::vector<std::string> &columns,
    const std::vector<int> &segment_doc_ids) const try {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  ARROW_ASSIGN_OR_RAISE(auto table, fetch_unsafe(columns, segment_doc_ids));
  if (!table)
    return arrow::Status::ExecutionError("Failed to fetch segment rows");
  return table;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Fetching segment rows");
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> Segment::fetch_record_batch(
    const std::vector<std::string> &columns,
    const std::vector<int> &segment_doc_ids) const {
  ARROW_ASSIGN_OR_RAISE(auto table, fetch(columns, segment_doc_ids));
  return table->CombineChunksToBatch();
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

arrow::Result<TablePtr> SegmentImpl::fetch_unsafe(
    const std::vector<std::string> &columns,
    const std::vector<int> &segment_doc_ids,
    bool allow_copy_oom_stream_retry) const {
  if (!validate(columns)) {
    return arrow::Status::Invalid("Invalid fetch columns");
  }

  auto converted = forward_fields_unsafe(columns);
  if (!converted.ok()) {
    LOG_ERROR("Convert field schema failed: %s",
              converted.status().ToString().c_str());
    return converted.status();
  }
  const auto fields = converted.MoveValueUnsafe();
  auto result_schema = std::make_shared<arrow::Schema>(fields);

  // Early return for empty segment doc IDs.
  if (segment_doc_ids.empty()) {
    arrow::ArrayVector empty_arrays;
    for (const auto &field : fields) {
      ARROW_ASSIGN_OR_RAISE(auto array, arrow::MakeEmptyArray(field->type()));
      empty_arrays.push_back(std::move(array));
    }
    return arrow::Table::Make(result_schema, empty_arrays, 0);
  }

  if (segment_meta_->doc_count() == 0) {
    LOG_ERROR("Segment has no rows");
    return arrow::Status::ExecutionError("Segment has no rows");
  }

  const auto *chunk_offsets = get_fetch_perf_chunk_offsets(columns);
  if (chunk_offsets != nullptr) {
    LOG_DEBUG("Fetch cached chunk layout for %zu rows", segment_doc_ids.size());
    return fetch_perf(columns, result_schema, segment_doc_ids, *chunk_offsets);
  }
  return fetch_normal(columns, result_schema, segment_doc_ids,
                      allow_copy_oom_stream_retry);
}

namespace {

// Deletion check for a persisted IPC segment. It maps each local row to its
// global doc ID through the immutable, owned GLOBAL_DOC_ID column, so a
// candidate takes neither the segment lock nor a segment reference. The
// delete bitmap is still consulted live, so deletes made during the query
// remain visible exactly as with the segment's own filter.
class PersistedDeletionFilter final : public IndexFilter {
 public:
  PersistedDeletionFilter(ForwardColumn::Ptr doc_ids,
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
    if (!delete_store_ || delete_store_->empty()) {
      return false;
    }
    uint64_t doc_id = 0;
    // An unknown row is not filtered, as with the segment's own filter.
    if (!lookup_global_doc_id(id, &doc_id)) {
      return false;
    }
    return delete_store_->is_deleted(doc_id);
  }

  bool has_fast_batch_filter() const override {
    return true;
  }

  void is_filtered_batch(const uint64_t *ids, size_t count,
                         uint8_t *out_filtered) const override {
    FilterDeletedRows(delete_store_.get(), ids, count, out_filtered,
                      [&](const uint64_t *rows, size_t n, auto emit) {
                        for (size_t i = 0; i < n; ++i) {
                          uint64_t doc_id = 0;
                          if (lookup_global_doc_id(rows[i], &doc_id)) {
                            emit(i, doc_id);
                          }
                        }
                      });
  }

  bool collect_unfiltered_offsets_bounded(
      uint64_t base_row, size_t count, size_t max_live,
      std::vector<uint32_t> *out_offsets) const override {
    out_offsets->clear();
    if (!delete_store_ || delete_store_->empty()) {
      if (count > max_live) return false;
      out_offsets->resize(count);
      for (size_t i = 0; i < count; ++i) {
        (*out_offsets)[i] = static_cast<uint32_t>(i);
      }
      return true;
    }

    constexpr size_t kChunk = 256;
    uint8_t deleted[kChunk];
    const auto &spans = doc_ids_->spans();
    const auto &arrays = doc_ids_->arrays();
    size_t pos = 0;
    while (pos < count) {
      const auto loc = doc_ids_->locate(base_row + static_cast<uint64_t>(pos));
      if (!loc) {
        // Unknown rows are not filtered, matching is_filtered().
        const size_t remaining = count - pos;
        if (out_offsets->size() + remaining > max_live) {
          return false;
        }
        for (; pos < count; ++pos) {
          out_offsets->push_back(static_cast<uint32_t>(pos));
        }
        return true;
      }
      const auto &span = spans[static_cast<size_t>(loc->chunk_index)];
      const int64_t chunk_len =
          arrays[static_cast<size_t>(loc->chunk_index)]->length();
      const size_t avail = static_cast<size_t>(chunk_len - loc->offset);
      const size_t take = std::min(count - pos, avail);
      const auto *ids = reinterpret_cast<const uint64_t *>(span.values) +
                        span.offset + loc->offset;
      for (size_t off = 0; off < take; off += kChunk) {
        const size_t n = std::min(kChunk, take - off);
        delete_store_->is_deleted_batch(ids + off, n, deleted);
        for (size_t j = 0; j < n; ++j) {
          if (!deleted[j]) {
            if (out_offsets->size() >= max_live) {
              return false;
            }
            out_offsets->push_back(static_cast<uint32_t>(pos + off + j));
          }
        }
      }
      pos += take;
    }
    return true;
  }

 private:
  bool lookup_global_doc_id(uint64_t row_id, uint64_t *doc_id) const {
    const auto location = doc_ids_->locate(row_id);
    if (!location) {
      return false;
    }
    const auto &span = doc_ids_->spans()[location->chunk_index];
    *doc_id = reinterpret_cast<const uint64_t *>(
        span.values)[span.offset + location->offset];
    return true;
  }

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
      // Locked fetch: writing segments, Parquet, and persisted IPC segments
      // whose read state could not be prepared.
      const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
      const auto rows = doc_ids_.size();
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

arrow::Result<ExecBatchPtr> SegmentImpl::fetch(
    const std::vector<std::string> &columns, int segment_doc_id) const try {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  ARROW_ASSIGN_OR_RAISE(auto row, fetch_exec_unsafe(columns, segment_doc_id));
  if (!row) return arrow::Status::ExecutionError("Failed to fetch segment row");
  return row;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Fetching segment row");
}

arrow::Result<ExecBatchPtr> SegmentImpl::fetch_exec_unsafe(
    const std::vector<std::string> &columns, int segment_doc_id) const {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return arrow::Status::Invalid("Empty columns");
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
      return persist_stores_[block_index]->fetch_result(columns, block_row);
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
        return memory_store_->fetch_result(columns, block_row);
      }
    }
  } else {
    ARROW_ASSIGN_OR_RAISE(
        auto table, fetch_unsafe(columns, std::vector<int>{segment_doc_id}));
    if (table) {
      std::vector<arrow::Datum> datums;
      for (const auto &col : table->columns()) {
        ARROW_ASSIGN_OR_RAISE(auto scalar, col->chunk(0)->GetScalar(0));
        datums.emplace_back(std::move(scalar));
      }

      ARROW_ASSIGN_OR_RAISE(auto batch, arrow::compute::ExecBatch::Make(
                                            datums, table->num_rows()));
      return std::make_shared<arrow::compute::ExecBatch>(std::move(batch));
    }
  }

  LOG_ERROR("Segment doc ID %d not found in persist segment", segment_doc_id);
  return arrow::Status::ExecutionError("Segment doc ID not found");
}

RecordBatchReaderPtr SegmentImpl::scan(
    const std::vector<std::string> &columns) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  if (closed_ || !validate(columns)) {
    return nullptr;
  }

  const std::vector<BlockMeta> &scalar_blocks =
      get_persist_block_metas(BlockType::SCALAR);
  if (scalar_blocks.size() != persist_stores_.size()) {
    LOG_ERROR(
        "Scalar block metadata count (%zu) does not match persist stores (%zu)",
        scalar_blocks.size(), persist_stores_.size());
    return nullptr;
  }

  std::map<std::pair<int64_t, int64_t>,
           std::vector<std::shared_ptr<arrow::ipc::RecordBatchReader>>>
      block_groups;
  std::map<std::pair<int64_t, int64_t>, std::unordered_set<std::string>>
      covered_columns;
  std::set<std::pair<int64_t, int64_t>> expected_ranges;
  bool emit_segment_row_id =
      std::find(columns.begin(), columns.end(), LOCAL_ROW_ID) != columns.end();
  std::vector<std::string> requested_non_virtual_cols;
  for (const auto &col : columns) {
    if (col != LOCAL_ROW_ID) {
      requested_non_virtual_cols.push_back(col);
    }
  }

  for (size_t i = 0; i < scalar_blocks.size(); ++i) {
    const auto &block = scalar_blocks[i];
    const auto &store = persist_stores_[i];
    auto key = std::make_pair(block.min_doc_id(), block.max_doc_id());
    if (block.doc_count() > 0) {
      expected_ranges.insert(key);
    }

    std::vector<std::string> interested_cols;
    for (const auto &col : columns) {
      if (block.contain_column(col)) {
        interested_cols.push_back(col);
      }
    }
    // DDL add_column blocks contain only the added column and legitimately lack
    // GLOBAL_DOC_ID; only add GLOBAL_DOC_ID when this block actually stores it.
    if (interested_cols.empty() && emit_segment_row_id &&
        block.contain_column(GLOBAL_DOC_ID)) {
      interested_cols.push_back(GLOBAL_DOC_ID);
    }

    if (interested_cols.empty()) {
      continue;
    }

    auto reader = store->scan(interested_cols);
    if (!reader) {
      LOG_ERROR("Failed to create scan reader for persist block %zu", i);
      return nullptr;
    }

    auto &covered = covered_columns[key];
    for (const auto &col : interested_cols) {
      covered.insert(col);
    }
    block_groups[key].push_back(std::move(reader));
  }

  if (memory_store_ && memory_store_->num_rows() > 0) {
    if (!segment_meta_->has_writing_forward_block()) {
      LOG_ERROR("Memory forward store has rows without writing block metadata");
      return nullptr;
    }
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
    if (!reader) {
      LOG_ERROR("Failed to create scan reader for memory forward store");
      return nullptr;
    }
    auto &mem_block = segment_meta_->writing_forward_block().value();
    auto key = std::make_pair(mem_block.min_doc_id(), mem_block.max_doc_id());
    expected_ranges.insert(key);
    auto &covered = covered_columns[key];
    for (const auto &col : memory_scan_columns) {
      covered.insert(col);
    }
    block_groups[key].push_back(std::move(reader));
  }

  // Non-empty segments must produce readers covering every doc range and every
  // requested non-virtual column so missing metadata cannot yield truncated or
  // empty scans.
  if (!doc_ids_.empty() && block_groups.empty()) {
    LOG_ERROR("Non-empty segment (%zu docs) produced no scan readers",
              doc_ids_.size());
    return nullptr;
  }
  for (const auto &range : expected_ranges) {
    auto group_it = block_groups.find(range);
    if (group_it == block_groups.end() || group_it->second.empty()) {
      LOG_ERROR("Missing scan readers for doc range [%lld, %lld]",
                static_cast<long long>(range.first),
                static_cast<long long>(range.second));
      return nullptr;
    }
    const auto &covered = covered_columns[range];
    for (const auto &col : requested_non_virtual_cols) {
      if (covered.find(col) == covered.end()) {
        LOG_ERROR("Requested column '%s' missing in doc range [%lld, %lld]",
                  col.c_str(), static_cast<long long>(range.first),
                  static_cast<long long>(range.second));
        return nullptr;
      }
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
    if (!merging_reader) {
      LOG_ERROR("Failed to create ColumnMergingReader for segment scan");
      return nullptr;
    }
    merged_readers.push_back(std::move(merging_reader));
  }

  return std::make_shared<CombinedRecordBatchReader>(std::move(merged_readers),
                                                     columns, target_schema);
}


////////////////////////////////////////////////////////////////////////////////////
// CombinedRecordBatchReader implementation
////////////////////////////////////////////////////////////////////////////////////

SegmentImpl::CombinedRecordBatchReader::CombinedRecordBatchReader(
    std::vector<std::shared_ptr<arrow::RecordBatchReader>> readers,
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &target_schema)
    : readers_(std::move(readers)),
      current_reader_index_(0),
      next_segment_row_id_to_emit_(0) {
  auto schema = !readers_.empty() ? readers_[0]->schema() : target_schema;
  if (schema) {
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

    readers_[current_reader_index_].reset();
    current_reader_index_++;
  }

  *batch = nullptr;
  return arrow::Status::OK();
}

bool SegmentImpl::ready_for_dump_block() {
  if (memory_store_) return memory_store_->is_full();
  return false;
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


Status SegmentImpl::prepare_column_change(
    const std::string &old_column_name, const FieldSchema *old_field_schema,
    const FieldSchema::Ptr &new_column_schema,
    const std::shared_ptr<arrow::ChunkedArray> &new_column,
    const std::vector<BlockMeta> &new_blocks, PendingColumn &pending) {
  pending.next_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  pending.next_schema = std::make_shared<CollectionSchema>(*collection_schema_);
  Status s;
  if (!new_column_schema) {
    s = pending.next_schema->drop_field(old_column_name);
  } else if (old_field_schema) {
    s = pending.next_schema->alter_field(old_column_name, new_column_schema);
  } else {
    s = pending.next_schema->add_field(new_column_schema);
  }
  CHECK_RETURN_STATUS(s);

  pending.next_persist_stores = persist_stores_;
  if (old_field_schema) {
    auto &persisted_blocks = pending.next_meta->persisted_blocks();
    std::vector<int> del_block_idx;
    for (size_t idx = 0; idx < persisted_blocks.size(); ++idx) {
      auto &block = persisted_blocks[idx];
      if (block.type() == BlockType::SCALAR &&
          block.contain_column(old_column_name)) {
        if (block.columns_.size() > 1) {
          block.del_column(old_column_name);
        } else {
          del_block_idx.push_back(static_cast<int>(idx));
        }
      }
    }
    for (int i = static_cast<int>(del_block_idx.size()) - 1; i >= 0; --i) {
      const int idx = del_block_idx[i];
      const BlockID del_id = persisted_blocks[idx].id_;
      pending.retired_files.push_back(FileHelper::MakeForwardBlockPath(
          path_, id(), del_id, !options_.enable_mmap_));
      persisted_blocks.erase(persisted_blocks.begin() + idx);
    }

    const auto &local_blocks = get_persist_block_metas(BlockType::SCALAR);
    std::vector<int> del_local_idx;
    for (size_t idx = 0; idx < local_blocks.size(); ++idx) {
      const auto &block = local_blocks[idx];
      if (block.contain_column(old_column_name) && block.columns_.size() == 1) {
        del_local_idx.push_back(static_cast<int>(idx));
      }
    }
    for (int i = static_cast<int>(del_local_idx.size()) - 1; i >= 0; --i) {
      pending.next_persist_stores.erase(pending.next_persist_stores.begin() +
                                        del_local_idx[i]);
    }
  }

  for (const auto &block : new_blocks) {
    const std::string file = FileHelper::MakeForwardBlockPath(
        path_, id(), block.id_, !options_.enable_mmap_);
    BaseForwardStore::Ptr store;
    if (options_.enable_mmap_) {
      store = std::make_shared<MmapForwardStore>(file);
    } else {
      store = std::make_shared<BufferPoolForwardStore>(file);
    }
    s = store->open();
    CHECK_RETURN_STATUS(s);
    pending.next_persist_stores.push_back(std::move(store));
    pending.next_meta->add_persisted_block(block);
  }

  // Build any inverted index changes in an independent directory so live
  // indexers stay untouched until manifest commit, and release `new_column`
  // immediately when Prepare returns.
  const bool had_old_col_index =
      old_field_schema && old_field_schema->has_invert_index();
  const bool want_new_col_index =
      new_column_schema && new_column_schema->has_invert_index();
  auto make_scalar_index_block = [&](BlockID block_id,
                                     std::vector<std::string> cols) {
    BlockMeta block;
    block.set_id(block_id);
    block.set_type(BlockType::SCALAR_INDEX);
    if (!doc_ids_.empty()) {
      block.set_doc_count(doc_ids_.size());
      block.set_min_doc_id(doc_ids_.front());
      block.set_max_doc_id(doc_ids_.back());
    }
    block.set_columns(std::move(cols));
    return block;
  };
  auto collect_invert_names = [](const CollectionSchema &schema) {
    std::vector<std::string> names;
    for (const auto &field : schema.invert_fields()) {
      names.push_back(field->name());
    }
    return names;
  };
  auto collect_invert_fields = [](const CollectionSchema &schema) {
    std::vector<FieldSchema> fields;
    for (const auto &field : schema.invert_fields()) {
      fields.push_back(*field);
    }
    return fields;
  };

  if (want_new_col_index) {
    auto block_id_res = try_allocate_block_id();
    if (!block_id_res.has_value()) {
      return block_id_res.error();
    }
    const BlockID new_block_id = block_id_res.value();
    const std::string new_invert_index_path =
        FileHelper::MakeInvertIndexPath(path_, id(), new_block_id);
    if (invert_indexers_) {
      pending.unpublished_artifacts.track_new_directory(new_invert_index_path);
      s = invert_indexers_->create_snapshot(new_invert_index_path);
      CHECK_RETURN_STATUS(s);

      auto existing_fields = collect_invert_fields(*collection_schema_);
      pending.next_indexer = InvertedIndexer::CreateAndOpen(
          collection_schema_->name(), new_invert_index_path, false,
          existing_fields, false);
      if (!pending.next_indexer) {
        LOG_ERROR("Failed to create scalar indexer");
        return Status::InternalError("Failed to create scalar indexer");
      }
      if (had_old_col_index) {
        s = pending.next_indexer->remove_column_indexer(old_column_name);
        CHECK_RETURN_STATUS(s);
      }
      s = pending.next_indexer->create_column_indexer(*new_column_schema);
      CHECK_RETURN_STATUS(s);
      pending.retired_dirs.push_back(invert_indexers_->working_dir());
    } else {
      pending.unpublished_artifacts.track_new_directory(new_invert_index_path);
      pending.next_indexer = InvertedIndexer::CreateAndOpen(
          collection_schema_->name(), new_invert_index_path, true,
          {*new_column_schema}, false);
      if (!pending.next_indexer) {
        LOG_ERROR("Failed to create scalar indexer");
        return Status::InternalError("Failed to create scalar indexer");
      }
    }

    auto column_indexer = (*pending.next_indexer)[new_column_schema->name()];
    s = insert_array_to_invert_indexer(new_column_schema, new_column,
                                       &column_indexer);
    CHECK_RETURN_STATUS(s);
    s = pending.next_indexer->seal({new_column_schema->name()});
    CHECK_RETURN_STATUS(s);

    pending.next_meta->remove_scalar_index_block();
    pending.next_meta->add_persisted_block(make_scalar_index_block(
        new_block_id, collect_invert_names(*pending.next_schema)));
    pending.replace_indexer = true;
  } else if (had_old_col_index && invert_indexers_) {
    auto remaining_names = collect_invert_names(*pending.next_schema);
    pending.retired_dirs.push_back(invert_indexers_->working_dir());
    pending.next_meta->remove_scalar_index_block();
    pending.replace_indexer = true;

    if (!remaining_names.empty()) {
      auto block_id_res = try_allocate_block_id();
      if (!block_id_res.has_value()) {
        return block_id_res.error();
      }
      const BlockID new_block_id = block_id_res.value();
      const std::string new_invert_index_path =
          FileHelper::MakeInvertIndexPath(path_, id(), new_block_id);
      pending.unpublished_artifacts.track_new_directory(new_invert_index_path);
      s = invert_indexers_->create_snapshot(new_invert_index_path);
      CHECK_RETURN_STATUS(s);

      auto existing_fields = collect_invert_fields(*collection_schema_);
      pending.next_indexer = InvertedIndexer::CreateAndOpen(
          collection_schema_->name(), new_invert_index_path, false,
          existing_fields, false);
      if (!pending.next_indexer) {
        LOG_ERROR("Failed to create scalar indexer");
        return Status::InternalError("Failed to create scalar indexer");
      }
      s = pending.next_indexer->remove_column_indexer(old_column_name);
      CHECK_RETURN_STATUS(s);

      std::vector<std::string> unsealed;
      for (const auto &name : remaining_names) {
        auto col_indexer = (*pending.next_indexer)[name];
        if (col_indexer && !col_indexer->is_sealed()) {
          unsealed.push_back(name);
        }
      }
      s = unsealed.empty() ? pending.next_indexer->flush()
                           : pending.next_indexer->seal(unsealed);
      CHECK_RETURN_STATUS(s);

      pending.next_meta->add_persisted_block(
          make_scalar_index_block(new_block_id, std::move(remaining_names)));
    }
  }

  pending.next_block_state = build_persist_block_state(*pending.next_meta);
  return Status::OK();
}

Result<Segment::PreparedColumnCopy> SegmentImpl::prepare_column_change(
    SegmentID target, const std::function<Status(Segment *)> &change) {
  if (!version_manager_ || memory_store_ || target == id()) {
    return tl::make_unexpected(Status::FailedPrecondition(
        "Column preparation requires a sealed source"));
  }
  auto status = checkpoint_for_fts();
  CHECK_RETURN_STATUS_EXPECTED(status);
  const auto destination = FileHelper::MakeSegmentPath(path_, target);
  const auto directory = ailego::FileHelper::PathFromUtf8(destination);
  std::error_code error;
  if (!std::filesystem::create_directory(directory, error)) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot reserve column-change segment: ", destination, ": ",
        error.message()));
  }
  auto owner =
      version_manager_->fts_retirement()->track(destination, true, true);
  AILEGO_DEFER([&] {
    if (owner) {
      owner->retire_from_disk();
    }
  });
  auto metadata = std::make_shared<SegmentMeta>(*segment_meta_);
  metadata->set_id(target);
  metadata->remove_writing_forward_block();
  metadata->remove_fts_index_block();
  // Copy only committed dependencies. Never mutate a source CF or unlink a
  // forward block still referenced by the old authoritative manifest.
  for (const auto &block : metadata->persisted_blocks()) {
    std::string source;
    switch (block.type()) {
      case BlockType::SCALAR:
        source = FileHelper::MakeForwardBlockPath(seg_path_, block.id(),
                                                  !options_.enable_mmap_);
        break;
      case BlockType::SCALAR_INDEX:
        if (!invert_indexers_) {
          return tl::make_unexpected(
              Status::InternalError("Missing scalar index"));
        }
        // RocksDB snapshots pin a consistent SST set even if the source
        // still has a background compaction. Only immutable SSTs are linked.
        status = CopyScalarSnapshot(invert_indexers_, destination, block);
        CHECK_RETURN_STATUS_EXPECTED(status);
        continue;
      case BlockType::VECTOR_INDEX:
      case BlockType::VECTOR_INDEX_QUANTIZE:
        if (block.columns().size() != 1) {
          return tl::make_unexpected(
              Status::InternalError("Invalid vector block columns"));
        }
        source = block.type() == BlockType::VECTOR_INDEX
                     ? FileHelper::MakeVectorIndexPath(
                           seg_path_, block.columns()[0], block.id())
                     : FileHelper::MakeQuantizeVectorIndexPath(
                           seg_path_, block.columns()[0], block.id());
        break;
      default:
        return tl::make_unexpected(
            Status::NotSupported("Unsupported column-copy block"));
    }
    const auto source_path = ailego::FileHelper::PathFromUtf8(source);
    std::filesystem::copy(source_path, directory / source_path.filename(),
                          std::filesystem::copy_options::recursive, error);
    if (error) {
      return tl::make_unexpected(Status::InternalError(
          "Cannot copy column dependency: ", error.message()));
    }
  }
  for (const auto &block : segment_meta_->persisted_blocks()) {
    if (block.type() != BlockType::FTS_INDEX) {
      continue;
    }
    const auto fields = collection_schema_->fts_fields();
    auto copied_block = block;
    if (!block.fts_base_ && block.columns().empty()) {
      std::vector<std::string> columns;
      for (const auto &field : fields) {
        columns.push_back(field->name());
      }
      copied_block.set_columns(columns);
    }
    copied_block.fts_base_.reset();
    copied_block.set_doc_count(doc_ids_.size());
    auto prepared = FtsIndexer::PrepareMerged(
        {destination, target, copied_block, options_.enable_mmap_}, fields, 1,
        [&](size_t, const FieldSchema::Ptr &field, const auto &workspace) {
          return open_fts_source(field->name(), workspace);
        },
        {}, fts::FtsMergePolicy::kRewrite, version_manager_->fts_retirement());
    if (!prepared) {
      return tl::make_unexpected(prepared.error());
    }
    metadata->add_persisted_block(*(*prepared)->custom_block());
    // The parent candidate directory owns cleanup until publication.
    (*prepared)->preserve_files();
  }
  auto candidate =
      std::make_shared<SegmentImpl>(path_, *collection_schema_, *metadata,
                                    id_map_, delete_store_, version_manager_);
  status = candidate->Open(SegmentOptions{true, options_.enable_mmap_});
  CHECK_RETURN_STATUS_EXPECTED(status);
  status = change(candidate.get());
  CHECK_RETURN_STATUS_EXPECTED(status);
  if (candidate->invert_indexers_ &&
      !candidate->invert_indexers_->read_only()) {
    status = candidate->invert_indexers_->flush();
    CHECK_RETURN_STATUS_EXPECTED(status);
  }
  metadata = candidate->meta();
  auto changed_schema = candidate->collection_schema_;
  status = candidate->close();
  CHECK_RETURN_STATUS_EXPECTED(status);
  candidate.reset();
  status = SyncDirectoryTree(directory);
  CHECK_RETURN_STATUS_EXPECTED(status);
  status = DurableFile::SyncDirectory(path_);
  CHECK_RETURN_STATUS_EXPECTED(status);
  auto opened = Segment::Open(path_, *changed_schema, *metadata, id_map_,
                              delete_store_, version_manager_,
                              SegmentOptions{true, options_.enable_mmap_});
  if (!opened) {
    return tl::make_unexpected(opened.error());
  }
  return PreparedColumnCopy{std::move(*opened), std::move(owner)};
}

void SegmentImpl::publish_prepared_column(PendingColumn &pending) noexcept {
  // Perform only noexcept state swaps here. Replaced stores/indexers remain in
  // `pending` and optional read states are rebuilt after all segments publish.
  static_assert(noexcept(segment_meta_->swap_block_meta(*pending.next_meta)));
  static_assert(noexcept(persist_stores_.swap(pending.next_persist_stores)));
  static_assert(noexcept(collection_schema_.swap(pending.next_schema)));
  static_assert(noexcept(persist_block_state_.swap(pending.next_block_state)));
  static_assert(noexcept(invert_indexers_.swap(pending.next_indexer)));
  std::unique_lock<std::shared_mutex> lock(seg_mtx_);
  persisted_read_state_.reset();
  persist_stores_.swap(pending.next_persist_stores);
  // Swap only block metadata in place so callers holding segment->meta() see
  // the published blocks without writing immutable id_.
  segment_meta_->swap_block_meta(*pending.next_meta);
  pending.next_meta = segment_meta_;
  collection_schema_.swap(pending.next_schema);
  persist_block_state_.swap(pending.next_block_state);
  if (pending.replace_indexer) {
    invert_indexers_.swap(pending.next_indexer);
  }
  invalidate_fetch_projection();
}

void SegmentImpl::rebuild_prepared_read_state() noexcept {
  std::unique_lock<std::shared_mutex> lock(seg_mtx_);
  publish_persisted_read_state();
}

void SegmentImpl::release_prepared_column_handles(
    PendingColumn &pending) noexcept {
  pending.next_persist_stores.clear();
  pending.next_indexer.reset();
  pending.next_block_state.reset();
  pending.next_schema.reset();
}

void SegmentImpl::retire_prepared_column(PendingColumn &pending) noexcept {
  // Drop replaced handles before retiring old files/dirs (required on Windows).
  release_prepared_column_handles(pending);
  for (const auto &file : pending.retired_files) {
    try {
      if (!FileHelper::RemoveFile(file)) {
        LOG_WARN("Failed to remove retired forward store file: %s",
                 file.c_str());
      }
    } catch (...) {
    }
  }
  for (const auto &dir : pending.retired_dirs) {
    try {
      if (!FileHelper::RemoveDirectory(dir)) {
        LOG_WARN("Failed to remove retired scalar index directory: %s",
                 dir.c_str());
      }
    } catch (...) {
    }
  }
  pending.retired_files.clear();
  pending.retired_dirs.clear();
}

Status SegmentImpl::check_add_column_block_id_headroom(
    const FieldSchema::Ptr &column_schema) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }
  const auto &scalar_blocks = get_persist_block_metas(BlockType::SCALAR);
  if (scalar_blocks.empty()) {
    return Status::NotSupported(
        "Add column is not supported for empty scalar segment");
  }
  const std::string &filter_column = scalar_blocks[0].columns()[0];
  size_t needed_ids = 0;
  for (const auto &block : scalar_blocks) {
    if (block.contain_column(filter_column)) {
      ++needed_ids;
    }
  }
  if (column_schema && column_schema->has_invert_index()) {
    ++needed_ids;
  }
  if (!has_block_id_headroom(needed_ids)) {
    LOG_ERROR("Segment %u block ID space exhausted (need %zu, next=%llu)", id(),
              needed_ids,
              static_cast<unsigned long long>(
                  block_id_allocator_.load(std::memory_order_relaxed)));
    return Status::InternalError("Segment block ID exhausted");
  }
  return Status::OK();
}

Status SegmentImpl::check_alter_column_block_id_headroom(
    const std::string &column_name,
    const FieldSchema::Ptr &new_column_schema) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }
  auto old_field_schema = collection_schema_->get_forward_field(column_name);
  if (!old_field_schema) {
    return Status::NotFound("Column not found: " + column_name);
  }
  const auto &scalar_blocks = get_persist_block_metas(BlockType::SCALAR);
  if (scalar_blocks.empty()) {
    return Status::NotSupported(
        "Add column is not supported for empty scalar segment");
  }
  size_t needed_ids = 0;
  for (const auto &block : scalar_blocks) {
    if (block.contain_column(column_name)) {
      ++needed_ids;
    }
  }
  const bool want_new_index =
      new_column_schema && new_column_schema->has_invert_index();
  const bool had_old_index = old_field_schema->has_invert_index();
  if (want_new_index) {
    ++needed_ids;
  } else if (had_old_index && invert_indexers_) {
    for (const auto &field : collection_schema_->invert_fields()) {
      if (field->name() != column_name) {
        ++needed_ids;
        break;
      }
    }
  }
  if (!has_block_id_headroom(needed_ids)) {
    LOG_ERROR("Segment %u block ID space exhausted (need %zu, next=%llu)", id(),
              needed_ids,
              static_cast<unsigned long long>(
                  block_id_allocator_.load(std::memory_order_relaxed)));
    return Status::InternalError("Segment block ID exhausted");
  }
  return Status::OK();
}

Status SegmentImpl::add_column(FieldSchema::Ptr column_schema,
                               const std::string &expression,
                               const AddColumnOptions & /*options*/,
                               PreparedColumnChange *prepared) {
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }
  {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    if (freezing_) {
      return Status::NotSupported("Segment is being dumped.");
    }
  }

  global_init();

  std::vector<std::shared_ptr<arrow::Field>> fields;
  arrow::Status status =
      ConvertCollectionSchemaToArrowFields(collection_schema_, &fields);
  if (!status.ok()) {
    return Status::InvalidArgument(
        "ConvertCollectionSchemaToArrowFields failed:", status.message());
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
    return Status::InvalidArgument("ConvertFieldSchemaToArrowField failed:",
                                   status.message());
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
      return Status::InternalError("MakeArrayOfNull failed");
    }
    auto array = result.ValueOrDie();
    new_column = std::make_shared<arrow::ChunkedArray>(
        std::vector<std::shared_ptr<arrow::Array>>{array});

  } else {
    // Parse Simple sql expression
    auto p_result = ParseToExpression(expression, physic_schema);
    if (!p_result.ok()) {
      return Status::InvalidArgument("parse expression failed:",
                                     p_result.status().message());
    }
    auto expr = p_result.ValueOrDie();

    auto result = ReadBlocksAsTable(scalar_blocks, path_, segment_meta_->id(),
                                    !options_.enable_mmap_);
    if (!result.ok()) {
      return Status::InternalError(result.status().message());
    }
    auto table = std::move(result).ValueOrDie();
    auto eval_result = EvaluateExpressionOnTable(table, column_schema->name(),
                                                 expr, expected_type);
    if (!eval_result.ok()) {
      return Status::InternalError("evaluate expression failed:",
                                   eval_result.status().message());
    }
    auto result_table = eval_result.ValueOrDie();
    if (result_table->num_columns() != 1) {
      return Status::InvalidArgument(
          "Expression result must have exactly one column");
    }
    new_column = result_table->column(0);
  }

  auto first_id = try_allocate_block_ids(filter_column_blocks.size());
  if (!first_id.has_value()) {
    return first_id.error();
  }
  std::vector<BlockMeta> new_blocks;
  auto pending = std::make_shared<PendingColumn>();
  status = WriteColumnInBlocks(
      column_schema->name(), new_column, filter_column_blocks, path_,
      segment_meta_->id(), [id = first_id.value()]() mutable { return id++; },
      !options_.enable_mmap_, &new_blocks, &pending->unpublished_artifacts);
  if (!status.ok()) {
    return Status::InternalError(status.message());
  }

  auto s = prepare_column_change("", nullptr, column_schema, new_column,
                                 new_blocks, *pending);
  CHECK_RETURN_STATUS(s);
  return finish_column_change(pending, prepared);
}

Status SegmentImpl::alter_column(const std::string &column_name,
                                 const FieldSchema::Ptr &new_column_schema,
                                 const AlterColumnOptions & /*options*/,
                                 PreparedColumnChange *prepared) {
  if (memory_store_) {
    return Status::NotSupported(
        "Add column is not supported for segment with memory store");
  }
  {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    if (freezing_) {
      return Status::NotSupported("Segment is being dumped.");
    }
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
    return Status::InternalError("ConvertFieldSchemaToArrowField failed: " +
                                 as.ToString());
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
    return Status::InternalError(result.status().message());
  }
  auto table = std::move(result).ValueOrDie();

  arrow::compute::Expression expr =
      arrow::compute::field_ref(old_field_schema->name());
  auto eval_result = EvaluateExpressionOnTable(table, new_column_name, expr,
                                               new_arrow_field->type());
  if (!eval_result.ok()) {
    return Status::InternalError("evaluate expression failed:",
                                 eval_result.status().message());
  }
  auto result_table = eval_result.ValueOrDie();
  if (result_table->num_columns() != 1) {
    return Status::InvalidArgument(
        "Expression result must have exactly one column");
  }
  auto new_column = result_table->column(0);

  auto first_id = try_allocate_block_ids(filter_column_blocks.size());
  if (!first_id.has_value()) {
    return first_id.error();
  }
  std::vector<BlockMeta> new_blocks;
  auto pending = std::make_shared<PendingColumn>();
  auto status = WriteColumnInBlocks(
      new_column_name, new_column, filter_column_blocks, path_,
      segment_meta_->id(), [id = first_id.value()]() mutable { return id++; },
      !options_.enable_mmap_, &new_blocks, &pending->unpublished_artifacts);
  if (!status.ok()) {
    return Status::InternalError(status.message());
  }

  auto s =
      prepare_column_change(column_name, old_field_schema, new_column_schema,
                            new_column, new_blocks, *pending);
  CHECK_RETURN_STATUS(s);
  return finish_column_change(pending, prepared);
}

Status SegmentImpl::drop_column(const std::string &column_name,
                                PreparedColumnChange *prepared) {
  if (memory_store_) {
    return Status::NotSupported(
        "Drop column is not supported for segment with memory store");
  }
  {
    std::shared_lock<std::shared_mutex> lock(seg_mtx_);
    if (freezing_) {
      return Status::NotSupported("Segment is being dumped.");
    }
  }
  auto old_field = collection_schema_->get_forward_field(column_name);
  if (!old_field) {
    return Status::NotFound("Column not found: " + column_name);
  }
  auto pending = std::make_shared<PendingColumn>();
  auto s = prepare_column_change(column_name, old_field, nullptr, nullptr, {},
                                 *pending);
  CHECK_RETURN_STATUS(s);
  return finish_column_change(pending, prepared);
}

Status SegmentImpl::finish_column_change(
    const std::shared_ptr<PendingColumn> &pending,
    PreparedColumnChange *prepared) {
  if (!prepared) {
    pending->unpublished_artifacts.disarm();
    publish_prepared_column(*pending);
    rebuild_prepared_read_state();
    retire_prepared_column(*pending);
    return Status::OK();
  }
  prepared->meta = pending->next_meta;
  prepared->disarm = [pending]() noexcept {
    pending->unpublished_artifacts.disarm();
  };
  prepared->publish = [this, pending]() noexcept {
    publish_prepared_column(*pending);
  };
  prepared->rebuild_read_state = [this]() noexcept {
    rebuild_prepared_read_state();
  };
  prepared->release_handles = [pending]() noexcept {
    release_prepared_column_handles(*pending);
  };
  prepared->retire = [pending]() noexcept { retire_prepared_column(*pending); };
  return Status::OK();
}

////////////////////////////////////////////////////////////////////////////////////
// Private methods implementation
////////////////////////////////////////////////////////////////////////////////////


std::unique_ptr<SegmentImpl::PersistBlockState>
SegmentImpl::build_persist_block_state(const SegmentMeta &meta) {
  auto state = std::make_unique<PersistBlockState>();
  auto *offsets = &state->offsets;
  auto *metas = &state->metas;
  for (const auto &block : meta.persisted_blocks()) {
    size_t type_index = static_cast<size_t>(block.type());
    if (block.type() == BlockType::SCALAR) {
      if (std::holds_alternative<std::vector<BlockMeta>>(
              (*metas)[type_index])) {
        std::get<std::vector<BlockMeta>>((*metas)[type_index]).push_back(block);
      } else {
        (*metas)[type_index] = std::vector<BlockMeta>{block};
        (*offsets)[type_index] = std::vector<int>();
      }
    } else if (block.type() == BlockType::VECTOR_INDEX ||
               block.type() == BlockType::VECTOR_INDEX_QUANTIZE) {
      if (block.columns().size() == 1) {
        auto column_name = block.columns()[0];
        if (!std::holds_alternative<
                std::unordered_map<std::string, std::vector<BlockMeta>>>(
                (*metas)[type_index])) {
          (*metas)[type_index] =
              std::unordered_map<std::string, std::vector<BlockMeta>>();
          (*offsets)[type_index] =
              std::unordered_map<std::string, std::vector<int>>();
        }
        std::get<std::unordered_map<std::string, std::vector<BlockMeta>>>(
            (*metas)[type_index])[column_name]
            .push_back(block);
      } else {
        LOG_ERROR("Add block meta: %s failed, block.columns.size != 1",
                  block.to_string().c_str());
      }
    }
  }

  calculate_block_offsets(*offsets, *metas);
  return state;
}

void SegmentImpl::fresh_persist_block_offset(bool appended_blocks) {
  if (!appended_blocks) {
    synced_block_count_ = 0;
  }
  auto next = build_persist_block_state(*segment_meta_);
  persist_block_state_.swap(next);
}

Result<SegmentImpl::PersistedReadStatePtr>
SegmentImpl::build_persisted_read_state() const {
  const bool fully_persisted =
      !memory_store_ && !segment_meta_->has_writing_forward_block();
  if (!options_.enable_mmap_ || (!fully_persisted && !options_.read_only_)) {
    return PersistedReadStatePtr{};
  }

  const auto &blocks = get_persist_block_metas(BlockType::SCALAR);
  if (blocks.size() != persist_stores_.size() ||
      (fully_persisted && blocks.empty() && !doc_ids_.empty())) {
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
  next->owning_views = fully_persisted;
  next->num_rows = static_cast<int64_t>(doc_ids_.size());
  ForwardColumn::ChunkLayouts forward_layouts;
  std::map<std::vector<uint64_t>, size_t> layouts;
  const auto fetch_row_count =
      options_.read_only_ ? segment_meta_->doc_count() : 0;
  size_t fetchable = 0;
  for (size_t i = 0; i < fields.size(); ++i) {
    auto &column = next->columns[fields[i]->name()];
    if (!errors[i].ok()) {
      column.forward = errors[i];
      continue;
    }
    column.data = std::make_shared<arrow::ChunkedArray>(std::move(chunks[i]),
                                                        fields[i]->type());
    if (fully_persisted) {
      // Keep field errors local to projections that actually request them.
      column.forward = ForwardColumn::Make(fields[i], column.data,
                                           next->num_rows, forward_layouts);
    }
    if (!options_.read_only_ || !column.forward.ok() ||
        column.data->num_chunks() == 0 ||
        static_cast<uint64_t>(column.data->length()) != fetch_row_count) {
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
  if (fully_persisted) {
    next->columns[LOCAL_ROW_ID].forward = ForwardColumn::MakeRowId(
        arrow::field(LOCAL_ROW_ID, arrow::uint64(), false), next->num_rows);
    if (delete_store_) {
      const auto &ids = next->columns.at(GLOBAL_DOC_ID).forward;
      if (!ids.ok()) {
        next->deletion_filter = ids.status();
      } else if (PersistedDeletionFilter::Supports(**ids)) {
        next->deletion_filter =
            std::make_shared<PersistedDeletionFilter>(*ids, delete_store_);
      }
    }
  }
  return PersistedReadStatePtr{std::move(next)};
}

void SegmentImpl::publish_persisted_read_state() noexcept {
  // Release the old state before building so its buffers never outlive the
  // schema and blocks they describe.
  persisted_read_state_.reset();
  try {
    const ailego::ElapsedTime elapsed;
    auto built = build_persisted_read_state();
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
  } catch (...) {
    // Optional read-state preparation and logging must never interrupt
    // publication. If building threw before installation, reads fall back to
    // locked fetch.
  }
}

void SegmentImpl::calculate_block_offsets(PersistBlockOffsetsArray &offsets,
                                          const PersistBlockMetasArray &metas) {
  for (size_t type_index = 0;
       type_index <= static_cast<size_t>(BlockType::VECTOR_INDEX_QUANTIZE);
       ++type_index) {
    auto &block_offsets = offsets[type_index];
    int current_offset = 0;

    // Visit the appropriate container based on the variant type
    std::visit(
        [&current_offset, &block_offsets](auto &&blocks) {
          using T = std::decay_t<decltype(blocks)>;

          if constexpr (std::is_same_v<T, std::vector<BlockMeta>>) {
            // For SCALAR type - simple vector
            auto &offset_vector = std::get<std::vector<int>>(block_offsets);
            offset_vector.clear();
            offset_vector.reserve(blocks.size());
            if (!blocks.empty()) {
              auto &filter_col_name = blocks[0].columns()[0];
              for (const auto &block : blocks) {
                if (!block.contain_column(filter_col_name)) continue;
                offset_vector.push_back(current_offset);
                current_offset += static_cast<int>(block.doc_count_);
              }
            }
          } else if constexpr (std::is_same_v<T, std::unordered_map<
                                                     std::string,
                                                     std::vector<BlockMeta>>>) {
            // For other types - map with column names
            auto &offset_map =
                std::get<std::unordered_map<std::string, std::vector<int>>>(
                    block_offsets);
            offset_map.clear();

            for (const auto &[column_name, block_list] : blocks) {
              auto &column_offsets = offset_map[column_name];
              column_offsets.reserve(block_list.size());
              int column_offset = 0;

              for (const auto &block : block_list) {
                column_offsets.push_back(column_offset);
                column_offset += static_cast<int>(block.doc_count_);
              }
            }
          }
        },
        metas[type_index]);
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

  return std::visit(visitor, persist_block_state_->metas[type_index]);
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

  return std::visit(visitor, persist_block_state_->offsets[type_index]);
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

  return std::visit(visitor, persist_block_state_->metas[type_index]);
}

Status SegmentImpl::load_persist_scalar_blocks() {
  {
    std::lock_guard<std::shared_mutex> doc_id_lock(doc_ids_mtx_);
    doc_ids_.reserve(segment_meta_->doc_count());
  }
  // The writing block is recovered from the WAL after the persisted blocks.
  bool has_persisted_rows = false;
  for (const auto &block : segment_meta_->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      has_persisted_rows |= block.doc_count() != 0;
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
        // DDL column blocks carry neither internal ID. Check the file too:
        // a damaged manifest can omit both IDs and hide live rows from
        // compaction, even when other blocks load successfully.
        const auto schema = forward_store->physic_schema();
        if (block.contain_column(USER_ID) || !schema ||
            !schema->GetAllFieldIndices(GLOBAL_DOC_ID).empty() ||
            !schema->GetAllFieldIndices(USER_ID).empty()) {
          return Status::InternalError(
              "Missing global document IDs in segment ", id(), " block ",
              block.id_);
        }
        continue;
      }
      const auto first_row = doc_ids_.size();
      auto rb_reader = forward_store->scan({GLOBAL_DOC_ID});
      if (!rb_reader) {
        LOG_ERROR("Failed to create scan reader for persist block %u",
                  block.id_);
        return Status::InternalError(
            "Failed to create scan reader for persist block ", block.id_);
      }
      while (true) {
        std::shared_ptr<arrow::RecordBatch> batch;
        auto status = rb_reader->ReadNext(&batch);
        if (!status.ok()) {
          LOG_ERROR("Read batch failed: %s", status.message().c_str());
          if (status.IsOutOfMemory()) {
            return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
          }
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
        {
          std::lock_guard<std::shared_mutex> doc_id_lock(doc_ids_mtx_);
          doc_ids_.insert(doc_ids_.end(), values,
                          values + uint64_array->length());
        }
      }
      const auto loaded = doc_ids_.size() - first_row;
      if (loaded != block.doc_count()) {
        // Keep the locked fetch fallback when IDs are available, but do not
        // let compaction turn a partial read into a permanent loss of rows.
        doc_id_count_status_ = Status::InternalError(
            "Global document ID count mismatch in segment ", id(), " block ",
            block.id_, ": expected ", block.doc_count(), ", loaded ", loaded);
        if (loaded == 0) return doc_id_count_status_;
      }
    }
  }

  if (has_persisted_rows && doc_ids_.empty()) {
    return Status::InternalError("No global document IDs in nonempty segment ",
                                 id());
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
    auto block_id_res = try_allocate_block_id();
    if (!block_id_res.has_value()) {
      return block_id_res.error();
    }
    const BlockID block_id = block_id_res.value();
    auto invert_path = FileHelper::MakeInvertIndexPath(path_, id(), block_id);
    auto collection_name = collection_schema_->name();
    invert_indexers_ = InvertedIndexer::CreateAndOpen(
        collection_name, invert_path, true, fields, options_.read_only_);
    if (!invert_indexers_) {
      LOG_ERROR("Failed to open scalar indexer");
      return Status::InternalError("Failed to open scalar indexer");
    }
    if (version_manager_) {
      invert_indexers_->pin_directory(
          version_manager_->fts_retirement()->track(invert_path, true, false));
    }

    // scalar index block
    segment_meta_->add_persisted_block(
        BlockMeta{block_id, BlockType::SCALAR_INDEX, 0, 0, 0, field_names});

    return Status::OK();
  } else {
    for (const auto &block : segment_meta_->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR_INDEX) {
        auto directory = ScalarIndexDirectory::ForBlock(seg_path_, block);
        const auto &invert_path = directory.db;
        auto collection_name = collection_schema_->name();
        invert_indexers_ = InvertedIndexer::CreateAndOpen(
            collection_name, invert_path, false, fields, options_.read_only_);
        if (!invert_indexers_) {
          LOG_ERROR("Failed to open scalar indexer");
          return Status::InternalError("Failed to open scalar indexer");
        }
        if (version_manager_) {
          auto &owner = index_file_owners_[directory.root];
          owner = version_manager_->fts_retirement()->track(directory.root,
                                                            true, false);
          invert_indexers_->pin_directory(owner);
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
      if (version_manager_) {
        index_file_owners_[index_path] =
            version_manager_->fts_retirement()->track(index_path, false, false);
      }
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
      memory_vector_block_ids_.clear();
      quant_memory_vector_block_ids_.clear();
    }
  });
  if (!segment_meta_->has_writing_forward_block()) {
    return Status::NotSupported("Segment has no writing forward block");
  }
  // Pre-allocate all vector/quantizer block IDs and the next writing forward
  // block ID atomically before opening memory_store_ or creating any on-disk
  // index files so exhaustion leaves zero partial files and a subsequent
  // flush/close cannot fail for lack of a writing block ID.
  const size_t needed_vector_ids = count_writing_vector_block_ids();
  const size_t needed_next_writing =
      reserved_next_writing_block_id_.has_value() ? 0 : 1;
  const size_t total_needed = needed_vector_ids + needed_next_writing;
  uint64_t next_vector_block_id = 0;
  if (total_needed > 0) {
    auto base_id_res = try_allocate_block_ids(total_needed);
    if (!base_id_res.has_value()) {
      return base_id_res.error();
    }
    next_vector_block_id = base_id_res.value();
    if (needed_next_writing > 0) {
      reserved_next_writing_block_id_ =
          static_cast<BlockID>(next_vector_block_id + needed_vector_ids);
    }
  }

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

    if (index_params->quantize_type() == QuantizeType::UNDEFINED) {
      // create normal vector indexer
      FieldSchema normal_field(*field);
      normal_field.set_index_params(MakeDefaultVectorIndexParams(
          index_params->metric_type(),
          index_params->use_flat_contiguous_memory(),
          segment_detail::FlatStorageDataTypeForField(
              field->data_type(), index_params->flat_data_type())));
      const BlockID block_id = static_cast<BlockID>(next_vector_block_id++);
      auto vector_indexer =
          create_vector_indexer(field->name(), normal_field, block_id);
      if (!vector_indexer) {
        return Status::InternalError("Create vector column indexer failed: ",
                                     field->name());
      }
      memory_vector_indexers_.insert({field->name(), vector_indexer});
    } else {
      // first create normal vector indexer
      FieldSchema normal_field(*field);
      normal_field.set_index_params(MakeDefaultVectorIndexParams(
          index_params->metric_type(),
          index_params->use_flat_contiguous_memory(),
          segment_detail::FlatStorageDataTypeForField(
              field->data_type(), index_params->flat_data_type())));
      const BlockID block_id = static_cast<BlockID>(next_vector_block_id++);
      auto vector_indexer =
          create_vector_indexer(field->name(), normal_field, block_id);
      if (!vector_indexer) {
        return Status::InternalError("Create vector column indexer failed: ",
                                     field->name());
      }
      memory_vector_indexers_.insert({field->name(), vector_indexer});

      // Uniform and PQ quantizers require dataset-level training.
      // Until optimize creates that index, retain only the raw writer Flat.
      if (index_params->quantize_type() == QuantizeType::UNIFORM_UINT7 ||
          index_params->quantize_type() == QuantizeType::UNIFORM_UINT8 ||
          index_params->quantize_type() == QuantizeType::UNIFORM_UINT4 ||
          index_params->quantize_type() == QuantizeType::PQ) {
        continue;
      }

      // second create quantize vector indexer
      const BlockID quant_block_id =
          static_cast<BlockID>(next_vector_block_id++);
      FieldSchema normal_quant_field(*field);
      normal_quant_field.set_index_params(MakeDefaultQuantVectorIndexParams(
          index_params->metric_type(), index_params->quantize_type(),
          index_params->quantizer_param()));
      auto quant_vector_indexer = create_vector_indexer(
          field->name(), normal_quant_field, quant_block_id, true);

      if (!quant_vector_indexer) {
        return Status::InternalError("Create vector column indexer failed: ",
                                     field->name());
      }
      quant_memory_vector_indexers_.insert(
          {field->name(), quant_vector_indexer});
    }
  }

  committed = true;
  return Status::OK();
}

Status SegmentImpl::recover(const WalReplayHooks &hooks) {
  // recover mem block meta
  const auto mem_block = segment_meta_->writing_forward_block().value();
  const auto first_replay_id = mem_block.min_doc_id();
  doc_id_allocator_.store(first_replay_id);

  const auto *root = segment_meta_->writing_fts_checkpoint();
  const uint64_t epoch = root ? root->wal_epoch : 0;
  std::string wal_file_path =
      epoch
          ? FileHelper::MakeWalEpochPath(seg_path_, epoch)
          : FileHelper::MakeWalPath(path_, segment_meta_->id(), mem_block.id_);
  if (!FileHelper::FileExists(wal_file_path)) {
    if (epoch) {
      return Status::InternalError("Committed WAL epoch is missing");
    }
    LOG_INFO("WAL recovery skipped: no WAL file exists [%s]",
             wal_file_path.c_str());
    if (!options_.read_only_ && hooks.before_replay) {
      hooks.before_replay();
    }
    return Status::OK();
  }

  WalFilePtr wal;
  WalOptions options;
  options.read_only = options_.read_only_;
  options.epoch = epoch;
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
    return Status::OK();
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
  bool wal_has_write = false;
  for (bool replay : {false, true}) {
    if (replay) {
      if (wal_has_write && !memory_store_ &&
          !collection_schema_->vector_fields().empty()) {
        // After validation, reclaim the previous writer's unpublished indexes
        // before replay allocates another set of IDs above the on-disk maximum.
        auto reclaim_s = reclaim_unpublished_vector_artifacts_for_recovery();
        if (!reclaim_s.ok()) {
          return recovery_error(0, reclaim_s);
        }
      }
      if (wal->prepare_for_read() != 0) {
        return Status::InternalError("Cannot rewind WAL file '", wal_file_path,
                                     "' to replay segment ", id());
      }
    }
    if (replay && hooks.before_replay) {
      hooks.before_replay();
    }
    uint64_t next_doc_id = first_replay_id;
    size_t row_number = doc_ids_.size();
    record_number = 0;
    while (true) {
      auto result =
          read_wal_document(*wal, &next_doc_id, record_number, row_number);
      if (!result) return recovery_error(record_number + 1, result.error());
      const auto &doc = *result;
      if (!doc) break;
      ++record_number;
      if (doc->get_operator() != Operator::DELETE) {
        ++row_number;
      }
      if (!replay) {
        if (doc->get_operator() != Operator::DELETE) {
          wal_has_write = true;
        }
        if (fts_indexer_) {
          auto s = fts_indexer_->prepare_write(*doc);
          if (!s.ok()) return recovery_error(record_number, s);
        }
        continue;
      }

      Status status;
      const auto op = doc->get_operator();
      if (op != Operator::DELETE) {
        status = prepare_append(*doc, true);
        if (!status.ok()) {
          return recovery_error(record_number, status);
        }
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
      if (hooks.after_record) {
        hooks.after_record(record_number);
      }
    }
  }

  auto repaired = wal->finish_replay();
  CHECK_RETURN_STATUS(repaired);
  wal_sequence_ = record_number;
  // FTS rows/TF/positions replay idempotently, but a crash may already have
  // flushed their statistics before the forward checkpoint was committed.
  // Recount exact lengths once, instead of counting replayed rows twice.
  if (fts_indexer_ && !epoch) {
    auto status = fts_indexer_->recover_statistics(doc_ids_.size());
    CHECK_RETURN_STATUS(status);
  }

  LOG_INFO(
      "WAL recovery completed: path[%s], segment[%d], total[%zu], "
      "insert[%zu], update[%zu], delete[%zu]",
      wal_file_path.c_str(), id(), record_number, inserts, updates, deletes);

  wal_file_ = std::move(wal);
  return Status::OK();
}

Result<Doc::Ptr> SegmentImpl::read_wal_document(WalFile &wal,
                                                uint64_t *next_doc_id,
                                                size_t sequence,
                                                size_t row) const try {
  auto record = wal.next();
  if (!record) return tl::make_unexpected(record.error());
  if (!*record) return Doc::Ptr{};

  std::string_view bytes = **record;
  std::optional<WalOperation> operation;
  if (const auto *root = segment_meta_->writing_fts_checkpoint()) {
    auto op = WalOperation::Decode(bytes);
    if (!op || op->epoch != root->wal_epoch || op->sequence != sequence ||
        op->schema_identity != root->schema_identity ||
        (op->kind != WalOperation::Kind::kDelete &&
         (op->new_id != *next_doc_id || op->parent_row != row)) ||
        (op->kind != WalOperation::Kind::kInsert &&
         op->old_id >= *next_doc_id)) {
      return tl::make_unexpected(
          Status::InternalError("WAL operation identity mismatch"));
    }
    operation = *op;
    bytes = op->payload;
  }
  auto doc = Doc::deserialize(reinterpret_cast<const uint8_t *>(bytes.data()),
                              bytes.size());
  if (!doc) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot decode the document payload (", bytes.size(), " bytes)."));
  }

  if (operation) {
    const auto kind = operation->kind;
    const auto expected =
        kind == WalOperation::Kind::kInsert
            ? Operator::INSERT
            : (kind == WalOperation::Kind::kReplace ? Operator::UPDATE
                                                    : Operator::DELETE);
    if (doc->get_operator() != expected ||
        (kind != WalOperation::Kind::kInsert &&
         doc->doc_id() != operation->old_id)) {
      return tl::make_unexpected(
          Status::InternalError("WAL payload disagrees with operation"));
    }
  }
  const auto op = doc->get_operator();
  if (op != Operator::INSERT && op != Operator::UPDATE &&
      op != Operator::DELETE) {
    const auto name = op == Operator::UPSERT
                          ? "UPSERT"
                          : std::to_string(static_cast<uint32_t>(op));
    return tl::make_unexpected(Status::NotSupported(
        "Cannot replay ", name, ". Expected INSERT, UPDATE, or DELETE."));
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

Status SegmentImpl::open_wal_file() {
  if (retired_wal_) {
    auto s = remove_retired_wal();
    CHECK_RETURN_STATUS(s);
  }
  auto mem_block = segment_meta_->writing_forward_block().value();
  const auto *root = segment_meta_->writing_fts_checkpoint();
  std::string wal_file_path =
      root ? FileHelper::MakeWalEpochPath(seg_path_, root->wal_epoch)
           : FileHelper::MakeWalPath(path_, segment_meta_->id(), mem_block.id_);
  WalOptions wal_option;
  wal_option.epoch = root ? root->wal_epoch : 0;
  wal_option.create_new = !root;
  wal_option.sync_interval_ms = options_.wal_sync_interval_ms_;
  if (WalFile::CreateAndOpen(wal_file_path, wal_option, &wal_file_) != 0) {
    LOG_ERROR("WAL open failed: unable to create/open WAL file [%s]",
              wal_file_path.c_str());
    return Status::InternalError("Failed to open wal file: ", wal_file_path);
  }

  LOG_INFO("WAL opened: path[%s], segment[%d], create_new[%d]",
           wal_file_path.c_str(), id(), wal_option.create_new);
  return Status::OK();
}

Status SegmentImpl::check_writable() const {
  if (freezing_ || frozen_) {
    return Status::NotSupported("Segment no longer accepts writes");
  }
  if (closed_ || options_.read_only_ ||
      (version_manager_ && version_manager_->requires_recovery())) {
    return Status::FailedPrecondition(
        "Segment is immutable or its commit requires recovery");
  }
  return Status::OK();
}

Status SegmentImpl::append_wal(const Doc &doc, std::string_view payload) {
  CHECK_RETURN_STATUS(check_writable());
  if (requires_writer_switch_unsafe()) {
    return Status::NotSupported("Segment no longer accepts writes");
  }
  if (finishing_memory_block_) {
    auto status = flush_checkpoint(true);
    CHECK_RETURN_STATUS(status);
  }
  const auto *root = segment_meta_->writing_fts_checkpoint();
  std::string buf;
  if (root) {
    WalOperation op;
    op.epoch = root->wal_epoch;
    op.schema_identity = root->schema_identity;
    op.sequence = wal_sequence_;
    op.payload = payload;
    if (doc.get_operator() != Operator::INSERT) {
      op.old_id = doc.doc_id();
      op.kind = doc.get_operator() == Operator::DELETE
                    ? WalOperation::Kind::kDelete
                    : WalOperation::Kind::kReplace;
    }
    if (op.kind != WalOperation::Kind::kDelete) {
      op.new_id = doc_id_allocator_.load();
      op.parent_row = static_cast<uint32_t>(doc_ids_.size());
    }
    auto encoded = op.encode();
    if (!encoded) {
      return encoded.error();
    }
    buf = std::move(*encoded);
    payload = buf;
  }

  if (!wal_file_) {
    auto s = open_wal_file();
    CHECK_RETURN_STATUS(s);
  }

  auto ret = wal_file_->append(payload);
  if (ret == WalFile::kRejectedAfterSyncFailure) {
    // The WAL stays failed and flush must report the original sync error.
    // This operation did not reach disk and is safe to reject per document.
    return Status::InternalError("Failed to append WAL: segment[", id(),
                                 "], pk[", doc.pk_ref(), "], operator[",
                                 static_cast<int>(doc.get_operator()), "]");
  }
  if (ret != 0) {
    if (version_manager_) {
      version_manager_->mark_requires_recovery();
    }
    LOG_ERROR("WAL append failed: segment[%d], pk[%s], operator[%d], ret[%d]",
              id(), doc.pk_ref().c_str(), static_cast<int>(doc.get_operator()),
              ret);
    return Status::FailedPrecondition(
        "WAL append uncertain; reopen required: segment[", id(), "], pk[",
        doc.pk_ref(), "], operator[", static_cast<int>(doc.get_operator()),
        "], ret[", ret, "]");
  }

  ++wal_sequence_;
  return Status::OK();
}

Status SegmentImpl::finish_memory_components(
    BaseForwardStore::Ptr persist_store,
    const std::optional<BlockMeta> &next_writing_block) {
  // Caller holds seg_mtx_ exclusively and has opened the persisted reader.
  // Stage all fallible allocations before releasing memory_store_ so an
  // allocation failure leaves pending batches intact for retry.
  auto block = segment_meta_->writing_forward_block().value();

  SegmentMeta next_meta = *segment_meta_;
  next_meta.add_persisted_block(BlockMeta{block.id_, block.type_,
                                          block.min_doc_id_, block.max_doc_id_,
                                          block.doc_count_, block.columns_});

  auto reserve_one = [](auto &vec) {
    if (vec.size() == vec.capacity()) {
      vec.reserve(std::max<size_t>(vec.capacity() * 2, vec.size() + 1));
    }
  };

  using VectorIndexerMap =
      std::unordered_map<std::string, std::vector<VectorColumnIndexer::Ptr>>;
  std::optional<VectorIndexerMap> staged_vector_indexers;
  std::vector<std::pair<std::vector<VectorColumnIndexer::Ptr> *,
                        VectorColumnIndexer::Ptr *>>
      vector_targets;
  bool need_staged_vectors = false;
  for (const auto &[column_name, _] : memory_vector_indexers_) {
    if (vector_indexers_.find(column_name) == vector_indexers_.end()) {
      need_staged_vectors = true;
      break;
    }
  }
  if (need_staged_vectors) {
    staged_vector_indexers = vector_indexers_;
  } else {
    vector_targets.reserve(memory_vector_indexers_.size());
  }
  for (auto &[column_name, indexer] : memory_vector_indexers_) {
    auto block_id = memory_vector_block_ids_.at(column_name);
    next_meta.add_persisted_block(BlockMeta{block_id,
                                            BlockType::VECTOR_INDEX,
                                            block.min_doc_id_,
                                            block.max_doc_id_,
                                            block.doc_count_,
                                            {column_name}});
    if (staged_vector_indexers) {
      (*staged_vector_indexers)[column_name].push_back(indexer);
    } else {
      auto &vec = vector_indexers_.find(column_name)->second;
      reserve_one(vec);
      vector_targets.emplace_back(&vec, &indexer);
    }
  }

  std::optional<VectorIndexerMap> staged_quant_vector_indexers;
  std::vector<std::pair<std::vector<VectorColumnIndexer::Ptr> *,
                        VectorColumnIndexer::Ptr *>>
      quant_targets;
  bool need_staged_quant = false;
  for (const auto &[column_name, _] : quant_memory_vector_indexers_) {
    if (quant_vector_indexers_.find(column_name) ==
        quant_vector_indexers_.end()) {
      need_staged_quant = true;
      break;
    }
  }
  if (need_staged_quant) {
    staged_quant_vector_indexers = quant_vector_indexers_;
  } else {
    quant_targets.reserve(quant_memory_vector_indexers_.size());
  }
  for (auto &[column_name, indexer] : quant_memory_vector_indexers_) {
    auto block_id = quant_memory_vector_block_ids_.at(column_name);
    next_meta.add_persisted_block(BlockMeta{block_id,
                                            BlockType::VECTOR_INDEX_QUANTIZE,
                                            block.min_doc_id_,
                                            block.max_doc_id_,
                                            block.doc_count_,
                                            {column_name}});
    if (staged_quant_vector_indexers) {
      (*staged_quant_vector_indexers)[column_name].push_back(indexer);
    } else {
      auto &vec = quant_vector_indexers_.find(column_name)->second;
      reserve_one(vec);
      quant_targets.emplace_back(&vec, &indexer);
    }
  }

  if (next_writing_block) {
    next_meta.set_writing_forward_block(*next_writing_block);
  }
  auto next_block_state = build_persist_block_state(next_meta);
  reserve_one(persist_stores_);

  // Commit phase: all remaining mutations are non-allocating and noexcept.
  // Swap only block metadata so immutable id_ is never written concurrently
  // with lock-free Segment::id() readers.
  static_assert(noexcept(segment_meta_->swap_block_meta(next_meta)));
  static_assert(noexcept(persist_block_state_.swap(next_block_state)));
  static_assert(noexcept(vector_indexers_.swap(*staged_vector_indexers)));
  static_assert(
      noexcept(quant_vector_indexers_.swap(*staged_quant_vector_indexers)));
  persist_stores_.push_back(std::move(persist_store));
  segment_meta_->swap_block_meta(next_meta);
  persist_block_state_.swap(next_block_state);
  if (staged_vector_indexers) {
    vector_indexers_.swap(*staged_vector_indexers);
  } else {
    for (auto &[vec, indexer] : vector_targets) {
      vec->push_back(std::move(*indexer));
    }
  }
  if (staged_quant_vector_indexers) {
    quant_vector_indexers_.swap(*staged_quant_vector_indexers);
  } else {
    for (auto &[vec, indexer] : quant_targets) {
      vec->push_back(std::move(*indexer));
    }
  }

  memory_vector_indexers_.clear();
  quant_memory_vector_indexers_.clear();
  memory_vector_block_ids_.clear();
  quant_memory_vector_block_ids_.clear();
  memory_store_.reset();
  return Status::OK();
}

Status SegmentImpl::flush_checkpoint_indexes() {
  // Keep terms durable before advancing the checkpoint and retiring the WAL.
  // Range statistics and compaction can wait until after the writer switch.
  // RocksDB FlushOptions::wait is true. Its completed flush synchronizes SST
  // and manifest dependencies; the shared ID map remains part of this boundary.
  auto fts_status = flush_fts_indexers();
  CHECK_RETURN_STATUS(fts_status);
  if (invert_indexers_) {
    auto status = invert_indexers_->flush();
    CHECK_RETURN_STATUS(status);
  }
  if (id_map_) {
    auto status = id_map_->flush();
    CHECK_RETURN_STATUS(status);
  }
  return Status::OK();
}

Result<BlockID> SegmentImpl::try_allocate_block_ids(size_t count) {
  if (count == 0) {
    return tl::make_unexpected(
        Status::InvalidArgument("Block ID allocation count must be positive"));
  }
  const uint64_t max_id = std::numeric_limits<BlockID>::max();
  uint64_t next = block_id_allocator_.load(std::memory_order_relaxed);
  while (true) {
    if (next > max_id || static_cast<uint64_t>(count - 1) > max_id - next) {
      LOG_ERROR("Segment %u block ID space exhausted (need %zu, next=%llu)",
                id(), count, static_cast<unsigned long long>(next));
      return tl::make_unexpected(
          Status::InternalError("Segment block ID exhausted"));
    }
    if (block_id_allocator_.compare_exchange_weak(
            next, next + static_cast<uint64_t>(count),
            std::memory_order_relaxed)) {
      return static_cast<BlockID>(next);
    }
  }
}

Result<BlockID> SegmentImpl::try_allocate_block_id() {
  return try_allocate_block_ids(1);
}

size_t SegmentImpl::count_writing_vector_block_ids() const {
  size_t needed_vector_ids = 0;
  for (const auto &field : collection_schema_->vector_fields()) {
    auto index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());
    ++needed_vector_ids;
    if (index_params->quantize_type() != QuantizeType::UNDEFINED &&
        index_params->quantize_type() != QuantizeType::UNIFORM_UINT7 &&
        index_params->quantize_type() != QuantizeType::UNIFORM_UINT8 &&
        index_params->quantize_type() != QuantizeType::UNIFORM_UINT4 &&
        index_params->quantize_type() != QuantizeType::PQ) {
      ++needed_vector_ids;
    }
  }
  return needed_vector_ids;
}

size_t SegmentImpl::needed_writing_lifecycle_block_ids() const {
  size_t needed = reserved_next_writing_block_id_.has_value() ? 0 : 1;
  if (!memory_store_) {
    needed += count_writing_vector_block_ids();
  }
  return needed;
}

bool SegmentImpl::has_block_id_headroom(size_t count) const {
  if (count == 0) {
    return true;
  }
  const uint64_t max_id = std::numeric_limits<BlockID>::max();
  const uint64_t next = block_id_allocator_.load(std::memory_order_relaxed);
  return next <= max_id && static_cast<uint64_t>(count - 1) <= max_id - next;
}

Status SegmentImpl::ensure_writing_block_id_headroom() const {
  if (!segment_meta_->has_writing_forward_block()) {
    return Status::NotSupported("Segment has no writing forward block");
  }
  const size_t needed = needed_writing_lifecycle_block_ids();
  if (!has_block_id_headroom(needed)) {
    LOG_ERROR("Segment %u block ID space exhausted (need %zu, next=%llu)", id(),
              needed,
              static_cast<unsigned long long>(
                  block_id_allocator_.load(std::memory_order_relaxed)));
    return Status::InternalError("Segment block ID exhausted");
  }
  return Status::OK();
}

Status SegmentImpl::sync_checkpoint(uint32_t delete_suffix, bool immutable,
                                    const DurableFile::Hook &hook) {
  const auto &blocks = segment_meta_->persisted_blocks();
  // Sealed/DDL candidates may have rewritten any block. The current writer
  // can reuse its durable prefix once authority exists. Replay starts with
  // an empty prefix so its first checkpoint includes all prior dependencies.
  const size_t first = !immutable && synced_block_count_ <= blocks.size() &&
                               version_manager_ &&
                               version_manager_->uses_commit_record()
                           ? synced_block_count_
                           : 0;
  for (size_t i = first; i < blocks.size(); ++i) {
    const auto &block = blocks[i];
    std::string file;
    if (block.type() == BlockType::SCALAR) {
      file = FileHelper::MakeForwardBlockPath(seg_path_, block.id(),
                                              !options_.enable_mmap_);
    } else if (block.type() == BlockType::VECTOR_INDEX &&
               block.columns().size() == 1) {
      file = FileHelper::MakeVectorIndexPath(seg_path_, block.columns()[0],
                                             block.id());
    } else if (block.type() == BlockType::VECTOR_INDEX_QUANTIZE &&
               block.columns().size() == 1) {
      file = FileHelper::MakeQuantizeVectorIndexPath(
          seg_path_, block.columns()[0], block.id());
    }
    // Run files are immutable. PublishNew already synced their data
    // and parent directory before allowing a descriptor to reference them.
    if (!file.empty()) {
      if (hook) {
        auto status = hook(DurableFile::Stage::kFileSync, file);
        CHECK_RETURN_STATUS(status);
      }
      auto status = DurableFile::SyncPath(file);
      CHECK_RETURN_STATUS(status);
    }
  }
  if (delete_store_ && version_manager_) {
    if (delete_suffix == UINT32_MAX) {
      delete_suffix = version_manager_->delete_snapshot_path_suffix();
    }
    const auto file =
        FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, delete_suffix);
    if (FileHelper::FileExists(file) ||
        (!immutable && !delete_store_->empty())) {
      auto status = DurableFile::SyncPath(file);
      CHECK_RETURN_STATUS(status);
    }
  }
  auto status = DurableFile::SyncDirectory(seg_path_);
  CHECK_RETURN_STATUS(status);
  return DurableFile::SyncDirectory(path_);
}

Status SegmentImpl::update_version(
    uint32_t delete_snapshot_path_suffix,
    std::optional<FtsWritingDescriptor> next_checkpoint) {
  if (!version_manager_) {
    return Status::OK();
  }
  std::optional<uint32_t> delete_suffix;
  if (delete_snapshot_path_suffix != UINT32_MAX) {
    delete_suffix = delete_snapshot_path_suffix;
  }
  if (!next_checkpoint) {
    return version_manager_->commit_checkpoint(segment_meta_, delete_suffix);
  }
  // Serialize the successor epoch in private metadata. The live block keeps
  // its current epoch until the manifest commits and the WAL is switched.
  auto metadata = std::make_shared<SegmentMeta>(*segment_meta_);
  auto &blocks = metadata->persisted_blocks();
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto &block = blocks[i];
    if (block.fts_writing_) {
      block.set_doc_count(next_checkpoint->row_frontier);
      block.fts_writing_ = std::move(next_checkpoint);
      auto status =
          version_manager_->commit_checkpoint(metadata, delete_suffix);
      if (status.ok()) {
        auto &live = segment_meta_->persisted_blocks()[i];
        live.set_doc_count(block.doc_count());
        live.fts_writing_ = std::move(block.fts_writing_);
      }
      return status;
    }
  }
  return Status::InternalError("Missing FTS checkpoint block");
}

Status SegmentImpl::scan_max_block_id_from_meta_and_disk(
    BlockID *out_max) const {
  BlockID max_block_id{0};
  const auto writing_block = segment_meta_->writing_forward_block();
  if (writing_block.has_value()) {
    max_block_id = writing_block.value().id();
  }
  for (const auto &block : segment_meta_->persisted_blocks()) {
    max_block_id = std::max(max_block_id, block.id());
  }

  // Advance block_id_allocator_ past any legal Zvec block artifacts left on
  // disk by an interrupted prepare before manifest commit. Scan unconditionally
  // because persisted segments are opened with read_only_=true even when the
  // owning Collection is writable and will later execute DDL on them.
  const std::string seg_dir = FileHelper::MakeSegmentPath(path_, id());
  if (FileHelper::DirectoryExists(seg_dir)) {
    std::error_code ec;
    std::filesystem::directory_iterator it(
        ailego::FileHelper::PathFromUtf8(seg_dir), ec);
    auto scan_status = segment_detail::ScanMaxZvecBlockIdFromIterator(
        it, std::filesystem::directory_iterator{}, ec, *collection_schema_,
        &max_block_id);
    if (!scan_status.ok()) {
      LOG_ERROR("Segment %u directory scan failed (%s): %s", id(),
                seg_dir.c_str(), scan_status.message().c_str());
      return scan_status;
    }
  }
  *out_max = max_block_id;
  return Status::OK();
}

Status SegmentImpl::reclaim_unpublished_vector_artifacts_for_recovery() {
  const auto writing_block = segment_meta_->writing_forward_block();
  if (!writing_block.has_value()) {
    return Status::OK();
  }
  const size_t needed = needed_writing_lifecycle_block_ids();
  const uint64_t max_id = std::numeric_limits<BlockID>::max();
  const uint64_t target_max_id = max_id >= needed ? max_id - needed : 0;

  std::unordered_set<BlockID> committed_ids;
  uint64_t max_non_reclaimed_id = writing_block->id();
  committed_ids.insert(writing_block->id());
  for (const auto &block : segment_meta_->persisted_blocks()) {
    committed_ids.insert(block.id());
    max_non_reclaimed_id = std::max<uint64_t>(max_non_reclaimed_id, block.id());
  }

  // Match only vector artifact prefixes that init_memory_components() creates
  // for the current schema.
  std::vector<std::string> allowed_vector_prefixes;
  for (const auto &field : collection_schema_->vector_fields()) {
    auto index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());
    allowed_vector_prefixes.push_back(field->name() + ".index.");
    if (index_params->quantize_type() != QuantizeType::UNDEFINED &&
        index_params->quantize_type() != QuantizeType::UNIFORM_UINT7 &&
        index_params->quantize_type() != QuantizeType::UNIFORM_UINT8 &&
        index_params->quantize_type() != QuantizeType::UNIFORM_UINT4 &&
        index_params->quantize_type() != QuantizeType::PQ) {
      allowed_vector_prefixes.push_back(field->name() + ".qindex.");
    }
  }
  if (allowed_vector_prefixes.empty()) {
    return Status::OK();
  }

  auto matches_writing_vector_artifact = [&](const std::string &filename,
                                             BlockID disk_id) {
    if (filename.size() <= 8 ||
        filename.compare(filename.size() - 8, 8, ".proxima") != 0) {
      return false;
    }
    const std::string_view stem(filename.data(), filename.size() - 8);
    const std::string id_str = std::to_string(disk_id);
    for (const auto &prefix : allowed_vector_prefixes) {
      if (stem.size() == prefix.size() + id_str.size() &&
          stem.compare(0, prefix.size(), prefix) == 0 &&
          stem.compare(prefix.size(), id_str.size(), id_str) == 0) {
        return true;
      }
    }
    return false;
  };

  const std::string seg_dir = FileHelper::MakeSegmentPath(path_, id());
  if (FileHelper::DirectoryExists(seg_dir)) {
    std::error_code ec;
    std::vector<std::filesystem::path> stale_files;
    std::filesystem::directory_iterator it(
        ailego::FileHelper::PathFromUtf8(seg_dir), ec);
    if (ec) {
      return Status::InternalError("Failed to enumerate segment directory: ",
                                   ec.message());
    }
    const std::filesystem::directory_iterator end;
    for (; it != end; it.increment(ec)) {
      const auto filename = it->path().filename();
      BlockID disk_id = 0;
      if (!segment_detail::ParseZvecBlockId(filename, *collection_schema_,
                                            &disk_id)) {
        continue;
      }
      bool reclaimable = false;
      // Writing indexes are allocated after their forward block. Leave older
      // files and every ID referenced by the manifest untouched.
      if (disk_id > writing_block->id() && committed_ids.count(disk_id) == 0 &&
          matches_writing_vector_artifact(
              ailego::FileHelper::PathToUtf8(filename), disk_id)) {
        std::error_code type_ec;
        if (std::filesystem::is_regular_file(it->symlink_status(type_ec)) &&
            !type_ec) {
          reclaimable = true;
        }
      }
      if (reclaimable) {
        stale_files.push_back(it->path());
      } else {
        max_non_reclaimed_id =
            std::max<uint64_t>(max_non_reclaimed_id, disk_id);
      }
    }
    if (ec) {
      return Status::InternalError("Failed to iterate segment directory: ",
                                   ec.message());
    }
    // Skip deletion entirely if non-reclaimable artifacts would still prevent
    // allocating the required writing lifecycle block IDs.
    if (stale_files.empty() || max_non_reclaimed_id > target_max_id) {
      return Status::OK();
    }
    for (const auto &stale_path : stale_files) {
      const auto remove_ec = FileHelper::RemoveUnpublishedIndex(stale_path);
      if (remove_ec) {
        LOG_WARN(
            "Failed to remove unpublished vector artifact '%s' during WAL "
            "recovery: %s",
            ailego::FileHelper::PathToUtf8(stale_path).c_str(),
            remove_ec.message().c_str());
      }
    }
  }

  BlockID max_block_id{0};
  auto s = scan_max_block_id_from_meta_and_disk(&max_block_id);
  CHECK_RETURN_STATUS(s);
  block_id_allocator_.store(static_cast<uint64_t>(max_block_id) + 1ULL);
  return Status::OK();
}

Status SegmentImpl::get_global_doc_ids(std::vector<int64_t> &doc_ids) const {
  std::shared_lock<std::shared_mutex> lock(seg_mtx_);
  const size_t n = doc_ids_.size();
  for (auto &doc_id : doc_ids) {
    if (doc_id == -1) continue;
    if (doc_id < 0 || static_cast<size_t>(doc_id) >= n) {
      return Status::InvalidArgument("segment_doc_id out of range: ", doc_id);
    }
    doc_id = static_cast<int64_t>(doc_ids_[doc_id]);
  }
  return Status::OK();
}


Result<uint64_t> SegmentImpl::get_global_doc_id(uint32_t segment_doc_id) const {
  // Read-only lookup into doc_ids_ via leaf lock (never acquires seg_mtx_,
  // avoiding AB-BA deadlock with dump() holding seg_mtx_ while awaiting FTS
  // iterators).
  std::shared_lock<std::shared_mutex> lock(doc_ids_mtx_);
  if (segment_doc_id >= doc_ids_.size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("segment_doc_id out of range"));
  }
  return doc_ids_[segment_doc_id];
}


////////////////////////////////////////////////////////////////////////////////////
// Segment factory methods implementation
////////////////////////////////////////////////////////////////////////////////////

Result<Segment::Ptr> Segment::CreateAndOpen(
    const std::string &path, const CollectionSchema &schema,
    SegmentID segment_id, uint64_t min_doc_id, const IDMap::Ptr &id_map,
    const DeleteStore::Ptr &delete_store,
    const VersionManager::Ptr &version_manager, const SegmentOptions &options,
    bool first_fts) {
  auto segment_path = FileHelper::MakeSegmentPath(path, segment_id);
  // Declared before `segment` so any opened handles close before cleanup
  // removes a newly created directory on create() failure or exception.
  UnpublishedArtifactGuard artifact_guard;
  auto pending_dir = UnpublishedArtifactGuard::prepare_directory(segment_path);
  // Reserve exclusively before creating owners or files. A failed create may
  // clean up only this private directory, never a preexisting segment.
  std::error_code error;
  if (!std::filesystem::create_directory(
          ailego::FileHelper::PathFromUtf8(segment_path), error)) {
    return tl::make_unexpected(Status::InternalError(
        "Segment create failed: cannot reserve directory [", segment_path,
        "]: ", error.message()));
  }
  artifact_guard.arm(pending_dir);

  auto segment = std::shared_ptr<SegmentImpl>(
      new SegmentImpl(path, schema, SegmentMeta(segment_id), id_map,
                      delete_store, version_manager));
  auto s = segment->create(options, min_doc_id, first_fts);
  if (!s.ok()) {
    (void)segment->destroy();
    segment.reset();
    if (version_manager) {
      version_manager->fts_retirement()->retry();
    }
    return tl::make_unexpected(s);
  }
  artifact_guard.disarm();
  return segment;
}

Result<Segment::Ptr> Segment::Open(const std::string &path,
                                   const CollectionSchema &schema,
                                   const SegmentMeta &segment_meta,
                                   const IDMap::Ptr &id_map,
                                   const DeleteStore::Ptr &delete_store,
                                   const VersionManager::Ptr &version_manager,
                                   const SegmentOptions &options,
                                   const WalReplayHooks &hooks) {
  auto segment = std::shared_ptr<SegmentImpl>(new SegmentImpl(
      path, schema, segment_meta, id_map, delete_store, version_manager));

  auto segment_path = FileHelper::MakeSegmentPath(path, segment_meta.id());
  // check path
  if (!FileHelper::DirectoryExists(segment_path)) {
    return tl::make_unexpected(Status::InternalError(
        "Segment open failed: segment path not found [", segment_path, "]"));
  }

  auto s = segment->Open(options, hooks);
  CHECK_RETURN_STATUS_EXPECTED(s);

  return segment;
}

////////////////////////////////////////////////////////////////////////////////////
// FTS integration (delegated to FtsIndexer)
////////////////////////////////////////////////////////////////////////////////////

Status SegmentImpl::open_fts_indexers(bool create, bool first_fts) {
  if (!collection_schema_->has_fts_field()) {
    return Status::OK();
  }

  if (create) {
    auto block_id_res = try_allocate_block_id();
    if (!block_id_res.has_value()) {
      return block_id_res.error();
    }
    const BlockID block_id = block_id_res.value();
    if (version_manager_ && (first_fts || version_manager_->use_fts_runs())) {
      auto created = fts::FtsWritingIndex::Open(
          seg_path_, id(), block_id, options_.enable_mmap_, *collection_schema_,
          version_manager_->fts_retirement(),
          version_manager_->fts_read_budget(),
          fts::FtsWritingOptions::WithBudget(
              version_manager_->fts_write_budget()));
      if (!created) {
        return created.error();
      }
      writing_fts_ = std::move(*created);
      std::vector<std::string> columns;
      for (const auto &field : collection_schema_->fts_fields()) {
        columns.push_back(field->name());
      }
      auto descriptor = writing_fts_->checkpoint(1);
      if (!descriptor) {
        return descriptor.error();
      }
      BlockMeta block{block_id, BlockType::FTS_INDEX,     0,
                      0,        descriptor->row_frontier, columns};
      block.fts_writing_ = std::move(*descriptor);
      segment_meta_->add_persisted_block(block);
      WalOptions options;
      options.sync_interval_ms = options_.wal_sync_interval_ms_;
      options.create_new = true;
      options.epoch = 1;
      if (WalFile::CreateAndOpen(FileHelper::MakeWalEpochPath(seg_path_, 1),
                                 options, &wal_file_) != 0 ||
          wal_file_->flush() != 0) {
        return Status::InternalError("Cannot create initial FTS WAL epoch");
      }
      auto status = DurableFile::SyncDirectory(seg_path_);
      CHECK_RETURN_STATUS(status);
      has_fts_ = true;
      return Status::OK();
    }
    auto fts_path = FileHelper::MakeFtsIndexPath(seg_path_, block_id);
    fts_indexer_ = FtsIndexer::CreateAndOpen(
        fts_path, collection_schema_->fts_fields(), true, false,
        version_manager_ ? version_manager_->fts_retirement() : nullptr);
    if (!fts_indexer_) {
      return Status::InternalError("open_fts_indexers: create failed at [",
                                   fts_path, "]");
    }
    segment_meta_->add_persisted_block(
        BlockMeta{block_id, BlockType::FTS_INDEX, 0, 0, 0, {}});
  } else {
    for (const auto &block : segment_meta_->persisted_blocks()) {
      if (block.type() == BlockType::FTS_INDEX) {
        if (block.fts_writing_) {
          if (!version_manager_ || !version_manager_->use_fts_runs()) {
            return Status::FailedPrecondition(
                "Missing FTS writing format gate");
          }
          auto opened = fts::FtsWritingIndex::Open(
              seg_path_, id(), block.id(), options_.enable_mmap_,
              *collection_schema_, version_manager_->fts_retirement(),
              version_manager_->fts_read_budget(),
              fts::FtsWritingOptions::WithBudget(
                  version_manager_->fts_write_budget()),
              &*block.fts_writing_);
          if (!opened) {
            return opened.error();
          }
          writing_fts_ = std::move(*opened);
          break;
        }
        if (block.fts_base_) {
          if (!version_manager_) {
            return Status::InternalError("Missing FTS version owner");
          }
          auto opened = FtsIndexer::OpenCustom(
              {seg_path_, id(), block, options_.enable_mmap_},
              collection_schema_->fts_fields(),
              version_manager_->fts_retirement());
          if (!opened) {
            return opened.error();
          }
          fts_indexer_ = std::move(*opened);
          break;
        }
        auto fts_path = FileHelper::MakeFtsIndexPath(seg_path_, block.id());
        fts_indexer_ = FtsIndexer::CreateAndOpen(
            fts_path, collection_schema_->fts_fields(), false,
            options_.read_only_,
            version_manager_ ? version_manager_->fts_retirement() : nullptr);
        if (!fts_indexer_) {
          return Status::InternalError("open_fts_indexers: open failed at [",
                                       fts_path, "]");
        }
        break;
      }
    }
  }

  has_fts_ = (fts_indexer_ != nullptr || writing_fts_ != nullptr);
  return Status::OK();
}

Status SegmentImpl::flush_fts_indexers() {
  if (!fts_indexer_) {
    return Status::OK();
  }
  return fts_indexer_->flush();
}

Status SegmentImpl::close_fts_indexers() {
  prepared_fts_.reset();
  writing_fts_.reset();
  if (fts_indexer_) {
    if (need_destroyed_ && fts_indexer_->custom_block()) {
      // Compaction retires the whole segment while queries can still pin its
      // sealed file. Charge that file before dropping the segment's reader.
      fts_indexer_->retire_files();
    }
    auto s = fts_indexer_->close();
    fts_indexer_.reset();
    return s;
  }
  return Status::OK();
}

Status SegmentImpl::prepare_fts_document(Doc &doc) {
  if (!writing_fts_) {
    return Status::OK();
  }
  prepared_fts_.reset();
  if (writing_fts_->rows() != doc_ids_.size()) {
    return Status::InternalError("FTS writing row frontier mismatch");
  }
  fts::FtsWritingIndex::Fields values;
  for (const auto &field : collection_schema_->fts_fields()) {
    values.emplace_back();
    if (doc.has_value(field->name())) {
      values.back() = doc.get_ref<std::string>(field->name());
    }
  }
  auto prepared = writing_fts_->prepare(values);
  if (!prepared) {
    return prepared.error();
  }
  prepared_fts_ = std::move(*prepared);
  return Status::OK();
}

Status SegmentImpl::migrate_fts_writer(std::atomic<bool> *stop_flag,
                                       bool *publishing) {
  std::lock_guard lock(seg_mtx_);
  if (writing_fts_) {
    return Status::OK();
  }
  if (frozen_ || !fts_indexer_ || !version_manager_ || options_.read_only_) {
    return Status::FailedPrecondition(
        "Migration requires a legacy writing FTS index");
  }
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return Status::Cancelled();
  }
  auto status = flush_checkpoint(true);
  CHECK_RETURN_STATUS(status);
  auto next_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  for (auto &block : next_meta->persisted_blocks()) {
    if (block.type() != BlockType::FTS_INDEX) {
      continue;
    }
    if (doc_ids_.size() > UINT32_MAX) {
      return Status::InvalidArgument(
          "Legacy FTS row domain exceeds run format");
    }
    block.set_doc_count(static_cast<uint32_t>(doc_ids_.size()));
    std::vector<std::string> names;
    for (const auto &field : collection_schema_->fts_fields()) {
      names.push_back(field->name());
    }
    block.set_columns(names);
    auto retirement = version_manager_->fts_retirement();
    // Drain private runs and the new epoch after their last writer closes.
    AILEGO_DEFER([&] { retirement->retry(); });
    auto next = fts::FtsWritingIndex::Open(
        seg_path_, id(), block.id(), options_.enable_mmap_, *collection_schema_,
        retirement, version_manager_->fts_read_budget(),
        fts::FtsWritingOptions::WithBudget(
            version_manager_->fts_write_budget()));
    if (!next) {
      return next.error();
    }
    status = (*next)->import_legacy(
        *fts_indexer_, {seg_path_, id(), block, options_.enable_mmap_},
        stop_flag);
    CHECK_RETURN_STATUS(status);
    if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
      return Status::Cancelled();
    }
    auto epoch = NextWalEpoch(seg_path_, 0);
    if (!epoch) {
      return epoch.error();
    }
    const auto path = FileHelper::MakeWalEpochPath(seg_path_, *epoch);
    auto root = (*next)->checkpoint(*epoch);
    if (!root) {
      return root.error();
    }
    block.fts_writing_ = std::move(*root);
    WalOptions options;
    options.sync_interval_ms = options_.wal_sync_interval_ms_;
    options.create_new = true;
    options.epoch = *epoch;
    fts::FtsFileOwner::Pointer epoch_owner;
    WalFilePtr wal;
    if (WalFile::CreateAndOpen(path, options, &wal) != 0) {
      return Status::InternalError("Cannot reserve migration WAL epoch");
    }
    epoch_owner = retirement->track(path, false, true);
    if (wal->flush() != 0) {
      return Status::InternalError("Cannot sync migration WAL epoch");
    }
    status = DurableFile::SyncDirectory(seg_path_);
    CHECK_RETURN_STATUS(status);
    auto candidate = version_manager_->get_current_version();
    candidate.reset_writing_segment_meta(next_meta);
    candidate.set_use_fts_runs(true);
    candidate.set_prefer_sealed_fts(true);
    if (stop_flag) {
      if (publishing != nullptr) {
        // No Phase 2 work follows: decide the race with cancel_optimize()
        // atomically before committing this irreversible format upgrade.
        if (stop_flag->exchange(true, std::memory_order_relaxed)) {
          return Status::Cancelled();
        }
        *publishing = true;
      } else if (stop_flag->load(std::memory_order_relaxed)) {
        return Status::Cancelled();
      }
    }
    status = version_manager_->commit(candidate);
    if (status.ok() || version_manager_->requires_recovery()) {
      epoch_owner->preserve();
      (*next)->preserve_checkpoint();
    }
    CHECK_RETURN_STATUS(status);
    (*next)->publish_checkpoint();
    version_manager_->select_fts_runs(true);
    writing_fts_ = std::move(*next);
    segment_meta_ = std::move(next_meta);
    if (wal_file_) {
      wal_file_->remove();
    }
    wal_file_ = std::move(wal);
    wal_sequence_ = 0;
    fts_indexer_->retire_files();
    fts_indexer_.reset();
    return Status::OK();
  }
  return Status::InternalError("Missing legacy FTS block");
}

Status SegmentImpl::copy_checkpoint(const std::string &destination) {
  std::shared_lock lock(seg_mtx_);
  const auto path = FileHelper::MakeSegmentPath(destination, id());
  const auto directory = ailego::FileHelper::PathFromUtf8(path);
  std::error_code error;
  if (!std::filesystem::create_directory(directory, error)) {
    return Status::InternalError("Cannot create snapshot segment: ",
                                 error.message());
  }
  auto copy = [&](const std::string &source) {
    auto file = ailego::FileHelper::PathFromUtf8(source);
    if (!std::filesystem::copy_file(file, directory / file.filename(), error)) {
      return Status::InternalError("Cannot copy checkpoint file: ", source,
                                   ": ", error.message());
    }
    return Status::OK();
  };
  for (const auto &block : segment_meta_->persisted_blocks()) {
    Status status;
    switch (block.type()) {
      case BlockType::SCALAR:
        status = copy(FileHelper::MakeForwardBlockPath(seg_path_, block.id(),
                                                       !options_.enable_mmap_));
        break;
      case BlockType::SCALAR_INDEX:
        if (!invert_indexers_) {
          return Status::InternalError("Missing snapshot scalar index");
        }
        status = CopyScalarSnapshot(invert_indexers_, path, block);
        break;
      case BlockType::VECTOR_INDEX:
      case BlockType::VECTOR_INDEX_QUANTIZE:
        if (block.columns().size() != 1) {
          return Status::InternalError("Invalid snapshot vector block");
        }
        status = copy(block.type() == BlockType::VECTOR_INDEX
                          ? FileHelper::MakeVectorIndexPath(
                                seg_path_, block.columns()[0], block.id())
                          : FileHelper::MakeQuantizeVectorIndexPath(
                                seg_path_, block.columns()[0], block.id()));
        break;
      case BlockType::FTS_INDEX:
        if (block.fts_writing_) {
          for (const auto &run : block.fts_writing_->runs) {
            status = copy(FileHelper::MakeFtsRunPath(seg_path_, block.id(),
                                                     run.generation, run.id));
            CHECK_RETURN_STATUS(status);
          }
          WalOptions options;
          options.create_new = true;
          options.epoch = block.fts_writing_->wal_epoch;
          WalFilePtr empty_epoch;
          if (WalFile::CreateAndOpen(
                  FileHelper::MakeWalEpochPath(path, options.epoch), options,
                  &empty_epoch) != 0 ||
              empty_epoch->flush() != 0 || empty_epoch->close() != 0) {
            return Status::InternalError(
                "Cannot create independent snapshot WAL");
          }
        } else if (block.fts_base_) {
          status = copy(FileHelper::MakeCustomFtsPath(
              seg_path_, block.id(), block.fts_base_->generation,
              block.fts_base_->base_id));
        } else {
          if (!fts_indexer_) {
            return Status::InternalError("Missing legacy snapshot FTS index");
          }
          status = fts_indexer_->create_snapshot(
              FileHelper::MakeFtsIndexPath(path, block.id()));
        }
        break;
      default:
        return Status::NotSupported("Unsupported snapshot block");
    }
    CHECK_RETURN_STATUS(status);
  }
  return Status::OK();
}

void SegmentImpl::publish_fts_checkpoint() {
  writing_fts_->publish_checkpoint();
}
void SegmentImpl::preserve_fts_checkpoint() {
  writing_fts_->preserve_checkpoint();
}

Status SegmentImpl::insert_fts_indexer(Doc &doc) {
  if (writing_fts_) {
    if (!prepared_fts_) {
      return Status::InternalError("Missing prepared FTS document");
    }
    writing_fts_->apply(*prepared_fts_);
    prepared_fts_.reset();
    return Status::OK();
  }
  if (!has_fts_) {
    return Status::OK();
  }
  for (const auto &field : collection_schema_->fts_fields()) {
    // Only replay lacks a prepared legacy row. Preserve historical long keys.
    if (doc.has_value(field->name())) {
      auto column = fts_indexer_->get(field->name());
      if (!column) {
        return Status::InternalError("Missing legacy FTS replay field");
      }
      auto s = column->insert(doc_ids_.size(),
                              doc.get_ref<std::string>(field->name()));
      if (!s) {
        return s.error();
      }
    }
  }
  return Status::OK();
}

Status SegmentImpl::dump_fts_indexers(const FtsIndexer::Ptr &fts_indexer) {
  if (!fts_indexer) {
    return Status::OK();
  }
  return fts_indexer->seal_all();
}

fts::FtsColumnIndexerPtr SegmentImpl::get_fts_indexer(
    const std::string &field_name) const {
  std::shared_lock lock(seg_mtx_);
  if (!fts_indexer_) {
    return nullptr;
  }
  return fts_indexer_->get(field_name);
}

Result<std::vector<fts::FtsResult>> SegmentImpl::fts_search(
    const std::string &field_name, const fts::FtsAstNode &ast,
    const fts::FtsQueryParams &params) {
  std::shared_lock lock(seg_mtx_);
  if (writing_fts_) {
    auto indexer = writing_fts_->reader(field_name);
    if (!indexer) {
      return tl::make_unexpected(indexer.error());
    }
    // The collection read barrier fixes this view through query completion.
    // A deletion filter may acquire seg_mtx_ again to translate a row.
    lock.unlock();
    return (*indexer)->search(ast, params);
  }
  auto indexer = fts_indexer_ ? fts_indexer_->get(field_name) : nullptr;
  lock.unlock();
  if (!indexer) {
    return tl::make_unexpected(
        Status::NotFound("FTS indexer not found: ", field_name));
  }

  return indexer->search(ast, params);
}

Status SegmentImpl::create_fts_index(
    const std::string &column, const IndexParams::Ptr &index_params,
    bool use_run_writer, SegmentMeta::Ptr *out_segment_meta,
    FtsIndexer::Ptr *out_fts_indexer,
    UnpublishedArtifactGuard *unpublished_artifacts) {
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

  // Build a new schema that includes the new FTS field for the snapshot open.
  auto new_schema = std::make_shared<CollectionSchema>(*collection_schema_);
  new_schema->get_field(column)->set_index_params(index_params);

  if (use_run_writer || (fts_indexer_ && fts_indexer_->custom_block()) ||
      (version_manager_ && version_manager_->prefer_sealed_fts()) ||
      (version_manager_ && version_manager_->uses_commit_record())) {
    auto prepared = prepare_fts_fields(*new_schema, column, use_run_writer);
    if (!prepared) {
      return prepared.error();
    }
    *out_segment_meta = std::move(prepared->metadata);
    *out_fts_indexer = std::move(prepared->indexer);
    return Status::OK();
  }

  auto new_segment_meta = std::make_shared<SegmentMeta>(*segment_meta_);
  new_segment_meta->remove_fts_index_block();
  auto block_id_res = try_allocate_block_id();
  if (!block_id_res.has_value()) {
    return block_id_res.error();
  }
  const BlockID block_id = block_id_res.value();
  auto new_fts_path = FileHelper::MakeFtsIndexPath(seg_path_, block_id);

  // Declared before `new_fts_indexer` so RocksDB handles close before cleanup
  // removes the uncommitted directory (required on Windows and avoids flush
  // errors on POSIX).
  UnpublishedArtifactGuard artifact_guard;
  FtsIndexer::Ptr new_fts_indexer;

  if (fts_indexer_) {
    // Snapshot existing fts DB, then open the copy with current schema.
    artifact_guard.track_new_directory(new_fts_path);
    auto s = fts_indexer_->create_snapshot(new_fts_path);
    CHECK_RETURN_STATUS(s);

    new_fts_indexer = FtsIndexer::CreateAndOpen(
        new_fts_path, collection_schema_->fts_fields(), false, false,
        version_manager_ ? version_manager_->fts_retirement() : nullptr);
  } else {
    // No existing fts DB — create a fresh one.
    artifact_guard.track_new_directory(new_fts_path);
    new_fts_indexer = FtsIndexer::CreateAndOpen(
        new_fts_path, new_schema->fts_fields(), true, false,
        version_manager_ ? version_manager_->fts_retirement() : nullptr);
  }
  if (!new_fts_indexer) {
    return Status::InternalError("create_fts_index: failed to open snapshot");
  }

  // If the field already exists in the snapshot (params change), remove it
  // first so we can recreate with the new params.
  if (new_fts_indexer->has_field(column)) {
    auto s = new_fts_indexer->remove_field_indexer(column);
    CHECK_RETURN_STATUS(s);
  }

  {
    auto new_field_schema = std::make_shared<FieldSchema>(
        column, field->data_type(), field->nullable(), index_params);
    auto s = new_fts_indexer->create_field_indexer(*new_field_schema);
    CHECK_RETURN_STATUS(s);
  }

  uint64_t expected_doc_count = 0;
  {
    std::shared_lock<std::shared_mutex> doc_id_lock(doc_ids_mtx_);
    expected_doc_count = doc_ids_.size();
  }

  // Scan forward store and replay all existing documents.
  auto reader = scan({column});
  if (!reader) {
    return Status::InternalError(
        "create_fts_index: failed to create scan reader for column: ", column);
  }
  {
    uint64_t replayed_rows = 0;
    while (true) {
      auto batch = reader->Next();
      if (!batch.ok()) {
        if (batch.status().IsOutOfMemory()) {
          return Status(
              StatusCode::RESOURCE_EXHAUSTED,
              "create_fts_index: scan failed: " + batch.status().message());
        }
        return Status::InternalError("create_fts_index: scan failed: ",
                                     batch.status().message());
      }
      auto batch_value = batch.ValueOrDie();
      if (!batch_value) {
        break;
      }
      auto col_idx = batch_value->schema()->GetFieldIndex(column);
      if (col_idx < 0) {
        return Status::InternalError(
            "create_fts_index: scanned batch missing column: ", column);
      }
      auto string_array = std::dynamic_pointer_cast<arrow::StringArray>(
          batch_value->column(col_idx));
      if (!string_array) {
        return Status::InternalError(
            "create_fts_index: scanned column is not string type: ", column);
      }
      for (int64_t i = 0; i < string_array->length(); ++i) {
        if (!string_array->IsNull(i)) {
          auto s = new_fts_indexer->insert(column,
                                           static_cast<uint32_t>(replayed_rows),
                                           string_array->GetString(i));
          CHECK_RETURN_STATUS(s);
        }
        replayed_rows++;
      }
    }
    if (replayed_rows != expected_doc_count) {
      return Status::InternalError(
          "create_fts_index: replayed row count mismatch for column ", column,
          ": scanned ", replayed_rows, ", expected ", expected_doc_count);
    }
  }

  // Seal the new field (flush + convert to BitPacked + drop side CFs).
  auto s = new_fts_indexer->seal(column);
  CHECK_RETURN_STATUS(s);

  s = new_fts_indexer->flush();
  CHECK_RETURN_STATUS(s);

  // Register the new block in segment meta.
  BlockMeta block;
  block.set_id(block_id);
  block.set_type(BlockType::FTS_INDEX);
  new_segment_meta->add_persisted_block(block);

  *out_segment_meta = new_segment_meta;
  *out_fts_indexer = new_fts_indexer;
  artifact_guard.release_to(unpublished_artifacts);

  return Status::OK();
}

Status SegmentImpl::drop_fts_index(
    const std::string &column, SegmentMeta::Ptr *out_segment_meta,
    FtsIndexer::Ptr *out_fts_indexer,
    UnpublishedArtifactGuard *unpublished_artifacts) {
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

  if (fts_indexer_->custom_block() ||
      (version_manager_ && version_manager_->prefer_sealed_fts()) ||
      (version_manager_ && version_manager_->uses_commit_record())) {
    auto prepared = prepare_fts_fields(*new_schema);
    if (!prepared) {
      return prepared.error();
    }
    *out_segment_meta = std::move(prepared->metadata);
    *out_fts_indexer = std::move(prepared->indexer);
    return Status::OK();
  }

  // Check if other FTS fields remain after removal.
  bool has_other_fts = new_schema->has_fts_field();

  if (has_other_fts) {
    auto block_id_res = try_allocate_block_id();
    if (!block_id_res.has_value()) {
      return block_id_res.error();
    }
    const BlockID block_id = block_id_res.value();
    auto new_fts_path = FileHelper::MakeFtsIndexPath(seg_path_, block_id);
    // Declared before `new_fts_indexer` so RocksDB handles close before
    // cleanup removes the uncommitted directory.
    UnpublishedArtifactGuard artifact_guard;
    FtsIndexer::Ptr new_fts_indexer;

    artifact_guard.track_new_directory(new_fts_path);
    auto s = fts_indexer_->create_snapshot(new_fts_path);
    CHECK_RETURN_STATUS(s);

    new_fts_indexer = FtsIndexer::CreateAndOpen(
        new_fts_path, collection_schema_->fts_fields(), false, false,
        version_manager_ ? version_manager_->fts_retirement() : nullptr);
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

    *out_fts_indexer = new_fts_indexer;
    artifact_guard.release_to(unpublished_artifacts);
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
  if (freezing_) {
    return Status::NotSupported("Segment is being dumped.");
  }
  collection_schema_ = std::make_shared<CollectionSchema>(schema);
  invalidate_fetch_projection();
  segment_meta_ = segment_meta;
  fresh_persist_block_offset();
  install_fts_index_unsafe(new_fts_indexer);
  return Status::OK();
}

void SegmentImpl::publish_fts_index(CollectionSchema::Ptr schema,
                                    PreparedFtsSeal prepared) {
  std::lock_guard lock(seg_mtx_);
  collection_schema_ = std::move(schema);
  invalidate_fetch_projection();
  segment_meta_ = std::move(prepared.metadata);
  // Only FTS blocks change; forward/vector row-offset caches stay valid.
  install_fts_index_unsafe(std::move(prepared.indexer));
}

void SegmentImpl::install_fts_index_unsafe(FtsIndexer::Ptr indexer) {
  if (indexer) {
    indexer->preserve_files();
  }
  auto retired = std::move(fts_indexer_);
  fts_indexer_ = std::move(indexer);
  has_fts_ = fts_indexer_ != nullptr;
  publish_persisted_read_state();
  if (retired && retired != fts_indexer_) {
    retired->retire_files();
  }
}

Result<Segment::PreparedFtsSeal> SegmentImpl::prepare_fts_fields(
    const CollectionSchema &schema, const std::string &rebuild_column,
    bool use_run_writer) {
  SegmentMeta::Ptr metadata;
  uint64_t rows;
  {
    std::shared_lock lock(seg_mtx_);
    if ((!frozen_ && segment_meta_->has_writing_forward_block()) ||
        !version_manager_) {
      return tl::make_unexpected(
          Status::FailedPrecondition("FTS DDL requires an immutable segment"));
    }
    metadata = std::make_shared<SegmentMeta>(*segment_meta_);
    rows = doc_ids_.size();
  }
  auto status = checkpoint_for_fts();
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  metadata->remove_writing_forward_block();
  metadata->remove_fts_index_block();
  auto fields = schema.fts_fields();
  if (fields.empty()) {
    return PreparedFtsSeal{std::move(metadata), nullptr};
  }
  if (rows > UINT32_MAX) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS DDL row domain exceeds v1 limit"));
  }
  std::vector<std::string> columns;
  for (const auto &field : fields) {
    columns.push_back(field->name());
  }
  auto block_id = try_allocate_block_id();
  if (!block_id) {
    return tl::make_unexpected(block_id.error());
  }
  BlockMeta block{*block_id,
                  BlockType::FTS_INDEX,
                  metadata->min_doc_id(),
                  metadata->max_doc_id(),
                  static_cast<uint32_t>(rows),
                  columns};
  auto space = fts::FtsSpoolWorkspace::AvailableBytes(seg_path_);
  if (!space) {
    return tl::make_unexpected(space.error());
  }
  auto prepared = FtsIndexer::PrepareGeneration(
      {seg_path_, id(), block, options_.enable_mmap_}, fields,
      version_manager_->fts_retirement(),
      [&](fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
          uint32_t ordinal) -> Result<fts::format::FieldMetadata> {
        if (identity.name == rebuild_column) {
          return build_fts_field(fields[ordinal], static_cast<uint32_t>(rows),
                                 std::move(identity), writer, ordinal, *space,
                                 use_run_writer);
        }
        auto source = open_fts_source(identity.name, writer->workspace());
        if (!source) {
          return tl::make_unexpected(source.error());
        }
        return FtsIndexer::RewriteField(*source, static_cast<uint32_t>(rows),
                                        std::move(identity), writer, ordinal);
      },
      {}, *space);
  if (!prepared) {
    return tl::make_unexpected(prepared.error());
  }
  metadata->add_persisted_block(*(*prepared)->custom_block());
  return PreparedFtsSeal{std::move(metadata), std::move(*prepared)};
}

Result<fts::format::FieldMetadata> SegmentImpl::build_fts_field(
    const FieldSchema::Ptr &field, uint32_t rows,
    fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
    uint32_t ordinal, uint64_t temporary_bytes, bool use_run_writer) {
  if (field->data_type() != DataType::STRING) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS rebuild requires a string field"));
  }
  // Only the changed field is analyzed again. Its private builder follows
  // the target collection's writing format and writes directly into the final
  // generation beside the unchanged fields.
  auto workspace = fts::FtsTempDirectory::Create(seg_path_);
  if (!workspace) {
    return tl::make_unexpected(workspace.error());
  }
  const auto &path = (*workspace)->path();
  FieldSchemaPtrList fields{field};
  FtsIndexer::Ptr indexer;
  fts::FtsWritingIndex::Ptr builder;
  auto field_id = try_allocate_block_id();
  if (!field_id) {
    return tl::make_unexpected(field_id.error());
  }
  const auto field_block_id = *field_id;
  if (use_run_writer) {
    CollectionSchema field_schema(collection_schema_->name());
    auto status = field_schema.add_field(field);
    CHECK_RETURN_STATUS_EXPECTED(status);
    auto private_files = fts::FtsRetirementQueue::ForDirectory(path);
    auto limits = fts::FtsWritingOptions::WithBudget(
        version_manager_->fts_write_budget());
    limits.temporary_bytes_per_job = temporary_bytes;
    auto created = fts::FtsWritingIndex::Open(
        path, id(), field_block_id, options_.enable_mmap_, field_schema,
        private_files, version_manager_->fts_read_budget(), limits);
    if (!created) {
      return tl::make_unexpected(created.error());
    }
    builder = std::move(*created);
  } else {
    indexer = FtsIndexer::CreateAndOpen(path + "/mutable", fields, true);
    if (!indexer) {
      return tl::make_unexpected(
          Status::InternalError("Cannot create private FTS rebuild index"));
    }
  }
  auto reader = scan({GLOBAL_DOC_ID, field->name()});
  if (!reader) {
    return tl::make_unexpected(
        Status::InternalError("Cannot scan FTS rebuild field"));
  }
  uint64_t row = 0;
  while (true) {
    auto batch = reader->Next();
    if (!batch.ok()) {
      return tl::make_unexpected(Status::InternalError(
          "FTS rebuild scan failed: ", batch.status().message()));
    }
    const auto &value = batch.ValueOrDie();
    if (!value) {
      break;
    }
    auto column = value->GetColumnByName(field->name());
    if (!column || column->type_id() != arrow::Type::STRING ||
        value->num_rows() < 0 ||
        static_cast<uint64_t>(value->num_rows()) > rows - row) {
      return tl::make_unexpected(
          Status::InternalError("Invalid FTS rebuild forward domain"));
    }
    auto strings = std::static_pointer_cast<arrow::StringArray>(column);
    for (int64_t i = 0; i < strings->length(); ++i, ++row) {
      if (builder) {
        std::optional<std::string_view> text;
        if (!strings->IsNull(i)) {
          text = strings->GetView(i);
        }
        auto prepared = builder->prepare({text});
        if (!prepared) {
          return tl::make_unexpected(prepared.error());
        }
        builder->apply(**prepared);
      } else if (!strings->IsNull(i)) {
        auto status = indexer->insert(field->name(), static_cast<uint32_t>(row),
                                      strings->GetString(i));
        if (!status.ok()) {
          return tl::make_unexpected(status);
        }
      }
    }
  }
  if (row != rows) {
    return tl::make_unexpected(
        Status::InternalError("Truncated FTS rebuild forward domain"));
  }
  if (builder) {
    return builder->finish_rebuilt_field(std::move(identity), writer, ordinal);
  }
  BlockMeta block{field_block_id,
                  BlockType::FTS_INDEX,
                  segment_meta_->min_doc_id(),
                  segment_meta_->max_doc_id(),
                  rows,
                  {field->name()}};
  FtsIndexer::CustomTarget target{seg_path_, id(), block,
                                  options_.enable_mmap_};
  // The mutable builder keeps BM25 totals in memory between checkpoints.
  // Publish them to the same keyspace before capturing the read snapshot.
  auto statistics = indexer->get(field->name())->flush();
  if (!statistics) {
    return tl::make_unexpected(statistics.error());
  }
  auto snapshot = indexer->capture_mutable(target, fields);
  if (!snapshot) {
    return tl::make_unexpected(snapshot.error());
  }
  return (*snapshot)->write_field(std::move(identity), {}, writer, ordinal);
}

}  // namespace zvec
