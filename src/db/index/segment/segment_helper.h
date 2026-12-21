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

#include <algorithm>
#include <atomic>
#include <charconv>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <variant>
#include <roaring.hh>
#include <arrow/record_batch.h>
#include <arrow/status.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/index_params.h>
#include "db/common/unpublished_artifact_guard.h"
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/common/index_filter.h"
#include "db/index/common/meta.h"
#include "zvec/core/framework/index_provider.h"
#include "segment.h"

namespace zvec {

namespace segment_detail {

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

// Both segment and block names use canonical decimal uint32 IDs.
inline bool ParseStorageId(std::string_view text, uint32_t *id) {
  if (text.empty() || (text.size() > 1 && text.front() == '0')) return false;
  const char *end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, *id);
  return parsed.ec == std::errc{} && parsed.ptr == end;
}

// Only the engine's exact <vector field>.(q)index.<id>.proxima names are
// candidates. Other files alongside the blocks belong to their owners.
inline bool ParseVectorBlockFile(const std::filesystem::path &name,
                                 const CollectionSchema &schema, BlockID *id) {
  if (name.extension() != ".proxima") return false;
  auto stem = name.stem();
  const auto number = ailego::FileHelper::PathToUtf8(stem.extension());
  if (number.size() < 2 ||
      !ParseStorageId(std::string_view(number).substr(1), id))
    return false;
  const auto prefix = stem.stem();
  return (prefix.extension() == ".index" || prefix.extension() == ".qindex") &&
         schema.get_vector_field(ailego::FileHelper::PathToUtf8(prefix.stem()));
}

inline bool ParseZvecBlockId(const std::filesystem::path &name,
                             const CollectionSchema &schema, BlockID *out) {
  const auto ext = name.extension();
  if (ext == ".proxima") return ParseVectorBlockFile(name, schema, out);
  const auto stem = name.stem();
  if (ext == ".wal") {
    return ParseStorageId(ailego::FileHelper::PathToUtf8(stem), out);
  }

  const auto prefix = stem.stem();
  if (((ext == ".ipc" || ext == ".parquet") && prefix == "scalar") ||
      (ext == ".rocksdb" && (prefix == "scalar.index" || prefix == "fts"))) {
    const auto number = ailego::FileHelper::PathToUtf8(stem.extension());
    return number.size() > 1 &&
           ParseStorageId(std::string_view(number).substr(1), out);
  }
  return false;
}

template <typename Iter>
Status ScanMaxZvecBlockIdFromIterator(Iter it, Iter end, std::error_code &ec,
                                      const CollectionSchema &schema,
                                      BlockID *max_block_id) {
  if (ec) {
    return Status::InternalError("Failed to enumerate segment directory: ",
                                 ec.message());
  }
  BlockID scanned_max = *max_block_id;
  for (; it != end; it.increment(ec)) {
    BlockID disk_id = 0;
    if (ParseZvecBlockId(it->path().filename(), schema, &disk_id)) {
      scanned_max = std::max(scanned_max, disk_id);
    }
  }
  // directory_iterator::increment(ec) transitions `it` to `end` on error, so
  // mid-iteration failures must be checked after the loop exits.
  if (ec) {
    return Status::InternalError("Failed to iterate segment directory: ",
                                 ec.message());
  }
  *max_block_id = scanned_max;
  return Status::OK();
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
  // Allocated before building when the final path uses a different ID from
  // the temporary directory. Custom metadata binds this stable final ID.
  std::optional<SegmentID> published_segment_id_;
  bool owns_temp_directory_{false};
  const IndexFilter::Ptr filter_;
  bool forward_use_parquet_;
  int concurrency_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
};

struct CreateVectorIndexTask {
  CreateVectorIndexTask(const Segment::Ptr &input_segment,
                        const std::string &column_to_build_vector_index,
                        const IndexParams::Ptr &index_params, int concurrency,
                        fts::FtsRetirementQueue::Pointer retirement = {},
                        bool durable = true)
      : input_segment_(input_segment),
        column_to_build_vector_index_(column_to_build_vector_index),
        index_params_(index_params),
        concurrency_(concurrency),
        retirement_(std::move(retirement)),
        durable_(retirement_ && durable) {}

  void preserve_files() const {
    for (const auto &owner : output_file_owners_) {
      owner->preserve();
    }
  }

  Segment::Ptr input_segment_;
  std::string column_to_build_vector_index_;  // if empty means create index for
  // all vector columns
  IndexParams::Ptr index_params_;
  int concurrency_;
  fts::FtsRetirementQueue::Pointer retirement_;
  bool durable_;

  // output
  // Declared before the indexers so files are removed after their handles
  // close.
  std::vector<fts::FtsFileOwner::Pointer> output_file_owners_;
  SegmentMeta::Ptr output_segment_meta_;
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      output_vector_indexers_;
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      output_quant_vector_indexers_;
};

struct DropVectorIndexTask {
  DropVectorIndexTask(const Segment::Ptr &input_segment,
                      const std::string &column_to_drop_vector_index,
                      bool durable = false,
                      fts::FtsRetirementQueue::Pointer retirement = {})
      : input_segment_(input_segment),
        column_to_drop_vector_index_(column_to_drop_vector_index),
        durable_(durable),
        retirement_(std::move(retirement)) {}

  Segment::Ptr input_segment_;
  std::string column_to_drop_vector_index_;

  bool durable_;
  fts::FtsRetirementQueue::Pointer retirement_;
  // Release private files after all mutable handles close.
  fts::FtsFileOwner::Pointer candidate_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  std::unordered_map<std::string, VectorColumnIndexer::Ptr>
      output_vector_indexers_;
};

struct CreateScalarIndexTask {
  CreateScalarIndexTask(
      const Segment::Ptr &input_segment,
      const std::vector<std::string> &columns_to_build_scalar_index,
      const IndexParams::Ptr &index_params, int concurrency,
      bool durable = false)
      : input_segment_(input_segment),
        columns_to_build_scalar_index_(columns_to_build_scalar_index),
        index_params_(index_params),
        concurrency_(concurrency),
        durable_(durable) {}

  Segment::Ptr input_segment_;
  std::vector<std::string> columns_to_build_scalar_index_;
  IndexParams::Ptr index_params_;
  int concurrency_;

  bool durable_;
  // Release private files after all mutable handles close.
  fts::FtsFileOwner::Pointer candidate_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  InvertedIndexer::Ptr output_scalar_indexer_;
};

struct DropScalarIndexTask {
  DropScalarIndexTask(Segment::Ptr input_segment,
                      std::vector<std::string> columns_to_drop_scalar_index,
                      bool durable = false)
      : input_segment_(input_segment),
        columns_to_drop_scalar_index_(columns_to_drop_scalar_index),
        durable_(durable) {}

  Segment::Ptr input_segment_;
  std::vector<std::string> columns_to_drop_scalar_index_;

  bool durable_;
  // Release private files after all mutable handles close.
  fts::FtsFileOwner::Pointer candidate_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  InvertedIndexer::Ptr output_scalar_indexer_;  // nullptr means no scalar index
};

struct CreateFtsIndexTask {
  CreateFtsIndexTask(Segment::Ptr input_segment, std::string column,
                     IndexParams::Ptr index_params, bool use_run_writer)
      : input_segment_(input_segment),
        column_(std::move(column)),
        index_params_(std::move(index_params)),
        use_run_writer_(use_run_writer) {}

  Segment::Ptr input_segment_;
  std::string column_;
  IndexParams::Ptr index_params_;
  bool use_run_writer_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  FtsIndexer::Ptr output_fts_indexer_;
  CollectionSchema::Ptr output_schema_;
};

struct DropFtsIndexTask {
  DropFtsIndexTask(Segment::Ptr input_segment, std::string column)
      : input_segment_(input_segment), column_(std::move(column)) {}

  Segment::Ptr input_segment_;
  std::string column_;

  // output
  SegmentMeta::Ptr output_segment_meta_;
  FtsIndexer::Ptr output_fts_indexer_;
  CollectionSchema::Ptr output_schema_;
};

// Independent from compaction/vector tasks: migrate a single sealed segment
// even when optimize has no purge or vector work to perform.
struct RewriteFtsTask {
  Segment::Ptr input_segment_;
  std::optional<Segment::PreparedFtsSeal> prepared_;
};

class SegmentTask {
 public:
  using Ptr = std::shared_ptr<SegmentTask>;

  using TaskInfo =
      std::variant<CompactTask, CreateVectorIndexTask, DropVectorIndexTask,
                   CreateScalarIndexTask, DropScalarIndexTask,
                   CreateFtsIndexTask, DropFtsIndexTask, RewriteFtsTask>;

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

  static Ptr CreateRewriteFtsTask(const RewriteFtsTask &task) {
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

  SegmentTask(const RewriteFtsTask &task) : task_info_(task) {}

  TaskInfo &task_info() {
    return task_info_;
  }

  // Prepared output determines the publication protocol, including the first
  // custom generation produced by an otherwise ordinary compaction task.
  bool requires_commit_record() const;

  UnpublishedArtifactGuard &unpublished_artifacts() {
    return unpublished_artifacts_;
  }

  void disarm_unpublished_artifacts() noexcept {
    unpublished_artifacts_.disarm();
  }

 private:
  // Destroyed after task_info_, so open indexer handles close before cleanup.
  UnpublishedArtifactGuard unpublished_artifacts_;
  TaskInfo task_info_;
};

class SegmentHelper {
 public:
  static Status Execute(SegmentTask::Ptr &task,
                        std::atomic<bool> *stop_flag = nullptr);

 private:
  static Status ExecuteCompactTask(
      CompactTask &task, UnpublishedArtifactGuard *unpublished_artifacts,
      std::atomic<bool> *stop_flag);

  static Status ExecuteCreateVectorIndexTask(
      CreateVectorIndexTask &task,
      UnpublishedArtifactGuard *unpublished_artifacts,
      std::atomic<bool> *stop_flag);

  static Status ExecuteCreateScalarIndexTask(
      CreateScalarIndexTask &task,
      UnpublishedArtifactGuard *unpublished_artifacts);

  static Status ExecuteDropVectorIndexTask(
      DropVectorIndexTask &task,
      UnpublishedArtifactGuard *unpublished_artifacts);

  static Status ExecuteDropScalarIndexTask(
      DropScalarIndexTask &task,
      UnpublishedArtifactGuard *unpublished_artifacts);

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
                             uint32_t *doc_count,
                             std::atomic<bool> *stop_flag = nullptr);

  static Status ReduceScalarIndex(
      InvertedIndexer::Ptr indexer,
      const std::shared_ptr<arrow::RecordBatch> &batch, uint32_t doc_id_offset);

  static Status ReduceVectorIndex(
      const CollectionSchema::Ptr schema,
      const std::vector<Segment::Ptr> &input_segments,
      const std::string &output_segment_path, const IndexFilter::Ptr &filter,
      std::function<BlockID()> &block_id_generator, uint64_t min_doc_id,
      uint64_t max_doc_id, uint32_t doc_count, int concurrency,
      std::vector<BlockMeta> *output_block_metas,
      std::atomic<bool> *stop_flag = nullptr);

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
      VectorColumnIndexer::Ptr *merged_indexer,
      std::atomic<bool> *stop_flag = nullptr);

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

  // Build a private FTS generation, accepting mixed custom/legacy inputs.
  // Pure legacy keeps the existing reducer until custom writes are enabled.
  //   - input_segments: ascending min_doc_id, non-overlapping row domains.
  //   - delete_row_id_bitmap: deleted positions in input scan order
  //     (shared with the vector path); empty for pure consolidation.
  static Status ReduceFts(const CollectionSchema::Ptr &schema,
                          const std::vector<Segment::Ptr> &input_segments,
                          const FtsIndexer::CustomTarget &target,
                          const roaring::Roaring &delete_row_id_bitmap,
                          std::function<BlockID()> &block_id_generator,
                          std::vector<BlockMeta> *output_block_metas,
                          std::atomic<bool> *stop_flag = nullptr);

  static arrow::Status FilterRecordBatch(
      const std::shared_ptr<arrow::RecordBatch> &batch,
      const IndexFilter::Ptr filter, uint32_t row_id_offset,
      std::shared_ptr<arrow::RecordBatch> *filtered,
      roaring::Roaring *delete_row_id_bitmap, uint64_t *min_doc_id,
      uint64_t *max_doc_id);
};

}  // namespace zvec
