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

#include <array>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <roaring.hh>
#include <arrow/record_batch.h>
#include <arrow/status.h>
#include <zvec/db/index_params.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/reserve_for_append.h"
#include "db/common/status_helper.h"
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/common/index_filter.h"
#include "db/index/common/meta.h"
#include "zvec/core/framework/index_provider.h"
#include "segment.h"

namespace zvec {

namespace segment_detail {

template <typename T>
using ColumnLists = std::unordered_map<std::string, std::vector<T>>;

template <typename T>
using PersistedBlocks =
    std::array<std::variant<std::vector<T>, ColumnLists<T>>,
               static_cast<size_t>(BlockType::VECTOR_INDEX_QUANTIZE) + 1>;

template <typename T>
void InitPersistBlockContainers(PersistedBlocks<T> &blocks) {
  for (auto type :
       {BlockType::VECTOR_INDEX, BlockType::VECTOR_INDEX_QUANTIZE}) {
    blocks[static_cast<size_t>(type)].template emplace<ColumnLists<T>>();
  }
}

// Copy active alternatives directly so libstdc++ never instantiates
// std::variant copy assignment for unordered_map alternatives (GCC 14 -O3
// emits a false-positive -Wfree-nonheap-object on that path).
template <typename T>
void CopyPersistBlockContainers(PersistedBlocks<T> &dst,
                                const PersistedBlocks<T> &src) {
  for (size_t i = 0; i < src.size(); ++i) {
    if (std::holds_alternative<ColumnLists<T>>(src[i])) {
      if (std::holds_alternative<ColumnLists<T>>(dst[i])) {
        std::get<ColumnLists<T>>(dst[i]) = std::get<ColumnLists<T>>(src[i]);
      } else {
        dst[i].template emplace<ColumnLists<T>>(
            std::get<ColumnLists<T>>(src[i]));
      }
    } else {
      if (std::holds_alternative<std::vector<T>>(dst[i])) {
        std::get<std::vector<T>>(dst[i]) = std::get<std::vector<T>>(src[i]);
      } else {
        dst[i].template emplace<std::vector<T>>(
            std::get<std::vector<T>>(src[i]));
      }
    }
  }
}

// Each writer emits at most one scalar block and one block per field per
// vector representation. The arrays own rollback even if the second map
// insertion or a column-name copy throws.
class BlockIndexAppendPlan {
 public:
  BlockIndexAppendPlan() = default;
  BlockIndexAppendPlan(const BlockIndexAppendPlan &) = delete;
  BlockIndexAppendPlan &operator=(const BlockIndexAppendPlan &) = delete;
  ~BlockIndexAppendPlan();

  Status prepare(PersistedBlocks<BlockMeta> &metas,
                 PersistedBlocks<int> &offsets,
                 const std::vector<BlockMeta> &blocks);
  void commit() noexcept;

 private:
  template <typename T>
  struct Slot {
    ColumnLists<T> *owner{nullptr};
    typename ColumnLists<T>::iterator position;
    std::vector<T> *list{nullptr};

    void prepare(ColumnLists<T> &map, const std::string &column) {
      auto [it, inserted] = map.try_emplace(column);
      if (inserted) {
        owner = &map;
        position = it;
      }
      list = &it->second;
    }
    void rollback() {
      if (owner) owner->erase(position);
    }
  };

  struct Entry {
    Slot<BlockMeta> metas;
    Slot<int> offsets;
    BlockMeta block;
    int offset{0};
  };
  std::array<Entry, 1 + 2 * kMaxVectorFieldSize> entries_;
  size_t count_{0};
};

// Under the segment's exclusive lock, prepare both maps as one transaction.
// One entry per raw/quantized field is sufficient for every valid schema.
class VectorAppendPlan {
 public:
  using Writers = std::unordered_map<std::string, VectorColumnIndexer::Ptr>;
  using Readers =
      std::unordered_map<std::string, std::vector<VectorColumnIndexer::Ptr>>;

  VectorAppendPlan() = default;
  VectorAppendPlan(const VectorAppendPlan &) = delete;
  VectorAppendPlan &operator=(const VectorAppendPlan &) = delete;
  ~VectorAppendPlan();

  Status prepare(Readers &raw, Writers &writers, Readers &quant,
                 Writers &quant_writers);
  void commit() noexcept;

 private:
  struct Entry {
    Readers *rollback;
    Readers::iterator slot;
    VectorColumnIndexer::Ptr *writer;
  };
  std::array<Entry, 2 * kMaxVectorFieldSize> entries_;
  size_t count_{0};
};

// Recovery uses the marker name and manifest membership. The tag is only
// diagnostic; closing the file suffices. False means another marker exists.
template <typename File = ailego::File>
Result<bool> CreateColumnStageMarker(const std::string &path) {
  File marker;
  if (!marker.create_exclusive(path.c_str())) {
    if (ailego::FileHelper::IsExist(path.c_str())) return false;
    return tl::make_unexpected(Status::InternalError(
        "Failed to create DDL marker: ", path,
        ", error: ", ailego::FileHelper::GetLastErrorString()));
  }
  static constexpr char kStageTag[] = "zvec-ddl-stage\n";
  (void)marker.write(kStageTag, sizeof(kStageTag) - 1);
  marker.close();
  return true;
}

enum class Presence { Exists, NotFound, Error };
Presence CheckPath(const std::string &path);
bool RemoveAndConfirm(const std::string &path, bool directory);

// A false result leaves the marker for the next writable open.
bool CleanupColumnArtifact(const std::string &path, bool checkpoint,
                           bool referenced);

// Own only a newly reserved checkpoint. A successful builder transfers
// this responsibility to its task until the collection publishes.
struct IndexStage {
  IndexStage() = default;
  IndexStage(const IndexStage &) = delete;
  IndexStage &operator=(const IndexStage &) = delete;

  ~IndexStage() noexcept {
    finish(false);
  }

  void finish(bool published) noexcept;
  std::string path;
};

inline uint64_t BlockKey(BlockType type, BlockID id) {
  return (static_cast<uint64_t>(type) << 32) | id;
}

template <typename Meta>
std::unordered_set<uint64_t> BuildBlockKeySet(const std::vector<Meta> &blocks) {
  std::unordered_set<uint64_t> keys;
  keys.reserve(blocks.size());
  for (const auto &block : blocks) {
    keys.insert(BlockKey(block.type(), block.id()));
  }
  return keys;
}

// Classify the whole segment before removing any files. If the lookup table
// cannot be built, leave all markers for the next writable open.
template <typename Meta, typename Artifact>
bool MarkReferencedColumnArtifacts(const std::vector<Meta> &blocks,
                                   bool enable_mmap,
                                   std::vector<Artifact> &staged) try {
  if (staged.empty()) return true;
  const auto kept = BuildBlockKeySet(blocks);
  for (auto &item : staged) {
    const bool format_matches =
        (item.type != BlockType::SCALAR) || (item.is_parquet == !enable_mmap);
    item.referenced =
        format_matches && kept.count(BlockKey(item.type, item.block_id));
  }
  return true;
} catch (const std::bad_alloc &) {
  return false;
}

// A column transaction keeps all created keys for rollback. Before publishing,
// partition them once and mark only the old scalar artifacts being retired.
struct ColumnBlockPlan {
  using Block = std::pair<BlockType, BlockID>;
  std::vector<Block> created;
  std::vector<Block> retired;
  std::vector<Block> committed_created;
  std::vector<Block> uncommitted_created;

  Status reserve_created() {
    return ReserveForAppend(created);
  }

  template <typename Meta, typename Mark>
  Status prepare(const std::vector<Meta> &original,
                 const std::vector<Meta> &next, Mark mark) {
    const auto kept = BuildBlockKeySet(next);
    committed_created.reserve(created.size());
    uncommitted_created.reserve(created.size());
    for (const auto &[type, id] : created) {
      auto &list = kept.count(BlockKey(type, id)) ? committed_created
                                                  : uncommitted_created;
      list.emplace_back(type, id);
    }
    retired.reserve(original.size());
    for (const auto &block : original) {
      const auto type = block.type();
      if (type != BlockType::SCALAR && type != BlockType::SCALAR_INDEX)
        continue;
      const auto id = block.id();
      if (kept.count(BlockKey(type, id))) continue;
      auto status = mark(type, id);
      if (!status.ok()) return status;
      retired.emplace_back(type, id);
    }
    return Status::OK();
  }
};

// Configurable Flat storage is a conversion from a dense FP32 field. Other
// field types keep the native Flat storage behavior they had before this
// option was introduced.
inline DataType FlatStorageDataTypeForField(DataType field_data_type,
                                            DataType configured_data_type) {
  return field_data_type == DataType::VECTOR_FP32 ? configured_data_type
                                                  : DataType::UNDEFINED;
}

// These quantizers encode each record independently and therefore produce a
// valid quantized index during insert, before optimize sees the full dataset.
//
// Rotated INT8/INT4 records are the exception: every index draws its own
// random rotation, and the merge copies records whose reformer names match
// without re-encoding them. Copying them into a new index would pair them with
// a different rotation, so they are rebuilt from the raw Flat sources.
inline bool CanReuseInsertTimeQuantizedVectors(
    const VectorIndexParams &params) {
  if (params.quantizer_param().enable_rotate()) {
    return false;
  }
  const QuantizeType quantize_type = params.quantize_type();
  return quantize_type == QuantizeType::FP16 ||
         quantize_type == QuantizeType::INT8 ||
         quantize_type == QuantizeType::INT4;
}

}  // namespace segment_detail

struct CompactTask {
  CompactTask(const std::string &collection_path,
              const CollectionSchema::Ptr &schema,
              const std::vector<Segment::Ptr> &input_segments,
              SegmentID output_segment_id, const IndexFilter::Ptr filter,
              bool forward_use_parquet, int concurrency)
      : collection_path_(collection_path),
        schema_(schema),
        input_segments_(input_segments),
        output_segment_id_(output_segment_id),
        filter_(std::move(filter)),
        forward_use_parquet_(forward_use_parquet),
        concurrency_(concurrency) {}

  const std::string collection_path_;
  const CollectionSchema::Ptr schema_;
  const std::vector<Segment::Ptr>
      input_segments_;  // size must > 1 when filter is nullptr; size could = 1
                        // when filter is not nullptr
  SegmentID output_segment_id_;
  const IndexFilter::Ptr filter_;
  bool forward_use_parquet_;
  int concurrency_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
};

// Both creating an index and reverting to Flat replace files in a sealed
// segment. Only newly built handles belong to the task until publication.
struct VectorIndexTask {
  explicit VectorIndexTask(const Segment::Ptr &input) : input_segment_(input) {}

  Segment::Ptr input_segment_;
  SegmentMeta::Ptr output_segment_meta_;
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      output_vector_indexers_;
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      output_quant_vector_indexers_;
};

struct CreateVectorIndexTask : VectorIndexTask {
  CreateVectorIndexTask(const Segment::Ptr &input_segment,
                        const std::string &column_to_build_vector_index,
                        const IndexParams::Ptr &index_params, int concurrency)
      : VectorIndexTask(input_segment),
        column_to_build_vector_index_(column_to_build_vector_index),
        index_params_(index_params),
        concurrency_(concurrency) {}

  // Empty builds all vector columns.
  std::string column_to_build_vector_index_;
  IndexParams::Ptr index_params_;
  int concurrency_;
};

struct DropVectorIndexTask : VectorIndexTask {
  DropVectorIndexTask(const Segment::Ptr &input_segment,
                      const std::string &column_to_drop_vector_index)
      : VectorIndexTask(input_segment),
        column_to_drop_vector_index_(column_to_drop_vector_index) {}

  std::string column_to_drop_vector_index_;
};

struct CreateScalarIndexTask {
  CreateScalarIndexTask(
      const Segment::Ptr &input_segment,
      const std::vector<std::string> &columns_to_build_scalar_index,
      const IndexParams::Ptr &index_params, int concurrency)
      : input_segment_(input_segment),
        columns_to_build_scalar_index_(columns_to_build_scalar_index),
        index_params_(index_params),
        concurrency_(concurrency) {}

  Segment::Ptr input_segment_;
  std::vector<std::string> columns_to_build_scalar_index_;
  IndexParams::Ptr index_params_;
  int concurrency_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  InvertedIndexer::Ptr output_scalar_indexer_;
};

struct DropScalarIndexTask {
  DropScalarIndexTask(Segment::Ptr input_segment,
                      std::vector<std::string> columns_to_drop_scalar_index)
      : input_segment_(input_segment),
        columns_to_drop_scalar_index_(columns_to_drop_scalar_index) {}

  Segment::Ptr input_segment_;
  std::vector<std::string> columns_to_drop_scalar_index_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  InvertedIndexer::Ptr output_scalar_indexer_;  // nullptr means no scalar index
};

struct CreateFtsIndexTask {
  CreateFtsIndexTask(Segment::Ptr input_segment, std::string column,
                     IndexParams::Ptr index_params)
      : input_segment_(input_segment),
        column_(std::move(column)),
        index_params_(std::move(index_params)) {}

  Segment::Ptr input_segment_;
  std::string column_;
  IndexParams::Ptr index_params_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  FtsIndexer::Ptr output_fts_indexer_;
};

struct DropFtsIndexTask {
  DropFtsIndexTask(Segment::Ptr input_segment, std::string column)
      : input_segment_(input_segment), column_(std::move(column)) {}

  Segment::Ptr input_segment_;
  std::string column_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  FtsIndexer::Ptr output_fts_indexer_;
};

class SegmentTask {
 public:
  using Ptr = std::shared_ptr<SegmentTask>;

  using TaskInfo =
      std::variant<CompactTask, CreateVectorIndexTask, DropVectorIndexTask,
                   CreateScalarIndexTask, DropScalarIndexTask,
                   CreateFtsIndexTask, DropFtsIndexTask>;

  static Ptr CreateCompactTask(const CompactTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

  static Ptr CreateCreateVectorIndexTask(const CreateVectorIndexTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

  static Ptr CreateDropVectorIndexTask(const DropVectorIndexTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

  static Ptr CreateCreateScalarIndexTask(const CreateScalarIndexTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

  static Ptr CreateDropScalarIndexTask(const DropScalarIndexTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

  static Ptr CreateCreateFtsIndexTask(const CreateFtsIndexTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

  static Ptr CreateDropFtsIndexTask(const DropFtsIndexTask &task) {
    return std::make_shared<SegmentTask>(task);
  }

 public:
  SegmentTask(const CompactTask &task) : task_info_(task) {}

  SegmentTask(const CreateVectorIndexTask &task) : task_info_(task) {}

  SegmentTask(const CreateScalarIndexTask &task) : task_info_(task) {}

  SegmentTask(const DropVectorIndexTask &task) : task_info_(task) {}

  SegmentTask(const DropScalarIndexTask &task) : task_info_(task) {}

  SegmentTask(const CreateFtsIndexTask &task) : task_info_(task) {}

  SegmentTask(const DropFtsIndexTask &task) : task_info_(task) {}

  TaskInfo &task_info() {
    return task_info_;
  }

  const VectorIndexTask *vector_task() const noexcept {
    if (auto *task = std::get_if<CreateVectorIndexTask>(&task_info_)) {
      return task;
    }
    return std::get_if<DropVectorIndexTask>(&task_info_);
  }

  void release_staged_index() noexcept;

  // Declared before task_info_ so the output handles are destroyed first.
  segment_detail::IndexStage staged_index;

 private:
  TaskInfo task_info_;
};

class SegmentHelper {
 public:
  static Status Execute(SegmentTask::Ptr &task);

 private:
  static Status ExecuteCompactTask(CompactTask &task);

  static Status ExecuteCreateVectorIndexTask(CreateVectorIndexTask &task);

  static Status ExecuteCreateScalarIndexTask(CreateScalarIndexTask &task,
                                             segment_detail::IndexStage &stage);

  static Status ExecuteDropVectorIndexTask(DropVectorIndexTask &task);

  static Status ExecuteDropScalarIndexTask(DropScalarIndexTask &task,
                                           segment_detail::IndexStage &stage);

 public:
  static Status ReduceScalar(const CollectionSchema::Ptr schema,
                             const std::vector<Segment::Ptr> &input_segments,
                             const std::string &output_segment_path,
                             const std::vector<std::string> &columns,
                             const IndexFilter::Ptr &filter,
                             bool forward_use_parquet,
                             std::function<BlockID()> &block_id_generator,
                             roaring::Roaring *delete_row_id_bitmap,
                             std::vector<BlockMeta> *output_block_metas,
                             uint64_t *min_doc_id, uint64_t *max_doc_id,
                             uint32_t *doc_count);

  // Rebuild the mutable indexes of the writing segment before WAL replay.
  static Status RebuildWritingIndexes(
      const CollectionSchema &schema, const SegmentMeta &meta,
      const std::string &segment_path,
      const std::vector<BaseForwardStore::Ptr> &stores, size_t row_count);

  static Status ReduceScalarIndex(
      InvertedIndexer::Ptr indexer,
      const std::shared_ptr<arrow::RecordBatch> &batch, uint32_t doc_id_offset);

  static Status ReduceVectorIndex(
      const CollectionSchema::Ptr schema,
      const std::vector<Segment::Ptr> &input_segments,
      const std::string &output_segment_path, const IndexFilter::Ptr &filter,
      std::function<BlockID()> &block_id_generator, uint64_t min_doc_id,
      uint64_t max_doc_id, uint32_t doc_count, int concurrency,
      std::vector<BlockMeta> *output_block_metas);

  // Merges `source_indexers` into a new VectorColumnIndexer at
  // `output_index_path`. When the first indexer is eligible for reuse (see
  // CanReuseFirstIndexer), its file is copied to the
  // output path and opened in-place as the merge base. If `merged_indexer` is
  // non-null, it receives the opened indexer (caller owns Close()); otherwise
  // the indexer is closed before returning.
  static Status MergeWithOptionalReuse(
      const std::string &output_index_path, const FieldSchema &index_field,
      std::vector<VectorColumnIndexer::Ptr> source_indexers,
      const IndexFilter::Ptr &filter, int concurrency,
      VectorColumnIndexer::Ptr *merged_indexer);

  // Returns a FieldSchema clone whose index_params is ready for building the
  // quantize indexer.
  //   - HNSW_RABITQ: clones index params, trains a RabitqConverter against
  //     `raw_vector_provider`, and attaches the resulting reformer and
  //     provider to the cloned params.
  //   - IVF_RABITQ: uses the cloned field unchanged because its builder owns
  //     KMeans and RaBitQ training.
  //   - Other quantize types: clones the field with its current index_params
  //     unchanged.
  // `raw_vector_provider` must remain alive until an HNSW_RABITQ quantize
  // indexer has been flushed; it may be null for other cases.
  static Status PrepareQuantizeField(
      const FieldSchema &field,
      const core::IndexProvider::Pointer &raw_vector_provider,
      std::shared_ptr<FieldSchema> *out_field);

  // Build a fresh FTS RocksDB under output_segment_path by streaming all
  // FTS fields from input_segments through FtsRocksdbReducer.
  //   - input_segments: ascending min_doc_id, contiguous doc_id range.
  //   - delete_row_id_bitmap: deleted positions in input scan order
  //     (shared with the vector path); empty for pure consolidation.
  static Status ReduceFts(const CollectionSchema::Ptr &schema,
                          const std::vector<Segment::Ptr> &input_segments,
                          const std::string &output_segment_path,
                          const roaring::Roaring &delete_row_id_bitmap,
                          std::function<BlockID()> &block_id_generator,
                          std::vector<BlockMeta> *output_block_metas);

  static arrow::Status FilterRecordBatch(
      const std::shared_ptr<arrow::RecordBatch> &batch,
      const IndexFilter::Ptr filter, uint32_t row_id_offset,
      std::shared_ptr<arrow::RecordBatch> *filtered,
      roaring::Roaring *delete_row_id_bitmap, uint64_t *min_doc_id,
      uint64_t *max_doc_id);
};

}  // namespace zvec
