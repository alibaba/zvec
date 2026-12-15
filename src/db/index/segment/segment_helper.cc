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

#include "segment_helper.h"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <roaring.hh>
#include <ailego/pattern/scope_guard.h>
#include <arrow/compute/api_vector.h>
#include <arrow/type_fwd.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/config.h>
#include <zvec/db/status.h>
#include <zvec/db/type.h>
#include "core/algorithm/hnsw_rabitq/rabitq_params.h"
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/common/rocksdb_context.h"
#include "db/common/typedef.h"
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_rocksdb_merge.h"
#include "db/index/column/fts_column/fts_rocksdb_reducer.h"
#include "db/index/column/fts_column/fts_types.h"
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/column/vector_column/engine_helper.hpp"
#include "db/index/column/vector_column/vector_column_indexer.h"
#include "db/index/common/index_filter.h"
#include "db/index/common/meta.h"
#include "db/index/storage/forward_writer.h"
#include "db/index/storage/store_helper.h"
#include "zvec/ailego/container/params.h"
#include "zvec/core/framework/index_factory.h"
#include "zvec/core/framework/index_meta.h"
#include "zvec/core/framework/index_reformer.h"

namespace zvec {

namespace segment_detail {

Presence CheckPath(const std::string &path) {
  std::error_code ec;
  const bool exists =
      std::filesystem::exists(ailego::FileHelper::PathFromUtf8(path), ec);
  if (ec) return Presence::Error;
  return exists ? Presence::Exists : Presence::NotFound;
}

bool RemoveAndConfirm(const std::string &path, bool directory) {
  const auto state = CheckPath(path);
  if (state == Presence::NotFound) return true;
  if (state == Presence::Error) return false;
  const bool removed = directory ? FileHelper::RemoveDirectory(path)
                                 : FileHelper::RemoveFile(path);
  return removed && CheckPath(path) == Presence::NotFound;
}

bool CleanupColumnArtifact(const std::string &path, bool checkpoint,
                           bool referenced) {
  // RocksDB may have left a temporary checkpoint even when its final
  // directory is referenced. Never delete a referenced artifact.
  if (checkpoint && !RemoveAndConfirm(path + ".tmp", true)) return false;
  if (!referenced && !RemoveAndConfirm(path, checkpoint)) return false;
  const auto marker = FileHelper::MakeColumnStageMarkerPath(path);
  return FileHelper::RemoveFile(marker);
}

void IndexStage::finish(bool published) noexcept {
  if (path.empty()) return;
  try {
    if (!CleanupColumnArtifact(path, true, published)) {
      LOG_WARN("Deferred index cleanup: %s", path.c_str());
    }
  } catch (...) {
    // A writable open can reconcile the marker against the manifest.
  }
  path.clear();
}

BlockIndexAppendPlan::~BlockIndexAppendPlan() {
  for (size_t i = 0; i < count_; ++i) {
    entries_[i].metas.rollback();
    entries_[i].offsets.rollback();
  }
}

Status BlockIndexAppendPlan::prepare(PersistedBlocks<BlockMeta> &metas,
                                     PersistedBlocks<int> &offsets,
                                     const std::vector<BlockMeta> &blocks) try {
  if (count_ || blocks.size() > entries_.size()) return ResourceExhausted();
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto &block = blocks[i];
    if (block.type() != BlockType::SCALAR &&
        ((block.type() != BlockType::VECTOR_INDEX &&
          block.type() != BlockType::VECTOR_INDEX_QUANTIZE) ||
         block.columns().size() != 1)) {
      return Status::InvalidArgument("Invalid writer block");
    }
    // This batch is bounded by the schema, independent of historical blocks.
    for (size_t j = 0; j < i; ++j) {
      if (blocks[j].type() == block.type() &&
          (block.type() == BlockType::SCALAR ||
           blocks[j].columns().front() == block.columns().front())) {
        return Status::InvalidArgument("Duplicate writer block");
      }
    }
  }
  // Complete all rehashes before saving any rollback iterators.
  for (auto type :
       {BlockType::VECTOR_INDEX, BlockType::VECTOR_INDEX_QUANTIZE}) {
    const auto i = static_cast<size_t>(type);
    auto reserve = [&](auto &map) {
      size_t missing = 0;
      for (const auto &block : blocks) {
        if (block.type() == type && !map.count(block.columns().front()))
          ++missing;
      }
      if (missing > map.max_size() - map.size()) return false;
      if (missing) map.reserve(map.size() + missing);
      return true;
    };
    if (!reserve(std::get<ColumnLists<BlockMeta>>(metas[i])) ||
        !reserve(std::get<ColumnLists<int>>(offsets[i]))) {
      return ResourceExhausted();
    }
  }
  for (const auto &block : blocks) {
    auto &entry = entries_[count_++];
    const auto i = static_cast<size_t>(block.type());
    if (block.type() == BlockType::SCALAR) {
      entry.metas.list = &std::get<std::vector<BlockMeta>>(metas[i]);
      entry.offsets.list = &std::get<std::vector<int>>(offsets[i]);
    } else {
      const auto &name = block.columns().front();
      entry.metas.prepare(std::get<ColumnLists<BlockMeta>>(metas[i]), name);
      entry.offsets.prepare(std::get<ColumnLists<int>>(offsets[i]), name);
    }
    auto &history = *entry.metas.list;
    auto &starts = *entry.offsets.list;
    if (history.size() != starts.size()) {
      return Status::FailedPrecondition("Inconsistent writer block offsets");
    }
    if (!starts.empty()) {
      const uint64_t end =
          static_cast<uint64_t>(starts.back()) + history.back().doc_count();
      if (end > std::numeric_limits<int>::max()) return ResourceExhausted();
      entry.offset = static_cast<int>(end);
    }
    auto status = ReserveForAppend(history);
    CHECK_RETURN_STATUS(status);
    status = ReserveForAppend(starts);
    CHECK_RETURN_STATUS(status);
    entry.block = block;
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
} catch (const std::length_error &) {
  return ResourceExhausted();
}

void BlockIndexAppendPlan::commit() noexcept {
  for (size_t i = 0; i < count_; ++i) {
    auto &entry = entries_[i];
    entry.metas.list->push_back(std::move(entry.block));
    entry.offsets.list->push_back(entry.offset);
    // Disarm rollback even if a later batch reuses this plan.
    entry.metas.owner = nullptr;
    entry.offsets.owner = nullptr;
    entry.offset = 0;
  }
  count_ = 0;
}

VectorAppendPlan::~VectorAppendPlan() {
  for (size_t i = 0; i < count_; ++i) {
    auto &entry = entries_[i];
    if (entry.rollback) entry.rollback->erase(entry.slot);
  }
}

Status VectorAppendPlan::prepare(Readers &raw, Writers &writers, Readers &quant,
                                 Writers &quant_writers) try {
  if (writers.size() > kMaxVectorFieldSize ||
      quant_writers.size() > kMaxVectorFieldSize) {
    return ResourceExhausted();
  }
  auto stage = [&](Readers &target, Writers &source) -> Status {
    size_t missing = 0;
    for (const auto &item : source) {
      if (!target.count(item.first)) ++missing;
    }
    // Finish rehashing before retaining any iterator into this map.
    if (missing) {
      if (missing > target.max_size() - target.size())
        return ResourceExhausted();
      target.reserve(target.size() + missing);
    }
    for (auto &[name, writer] : source) {
      auto [slot, inserted] = target.try_emplace(name);
      // Register ownership before the next potentially throwing operation.
      entries_[count_++] = {inserted ? &target : nullptr, slot, &writer};
      auto status = ReserveForAppend(slot->second);
      CHECK_RETURN_STATUS(status);
    }
    return Status::OK();
  };
  auto status = stage(raw, writers);
  CHECK_RETURN_STATUS(status);
  return stage(quant, quant_writers);
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
} catch (const std::length_error &) {
  return ResourceExhausted();
}

void VectorAppendPlan::commit() noexcept {
  for (size_t i = 0; i < count_; ++i) {
    auto &entry = entries_[i];
    entry.slot->second.push_back(std::move(*entry.writer));
  }
  count_ = 0;
}

}  // namespace segment_detail

void SegmentTask::release_staged_index() noexcept {
  if (staged_index.path.empty()) return;
  if (auto *task = std::get_if<CreateScalarIndexTask>(&task_info_))
    task->output_scalar_indexer_.reset();
  if (auto *task = std::get_if<DropScalarIndexTask>(&task_info_))
    task->output_scalar_indexer_.reset();
  if (auto *task = std::get_if<CreateFtsIndexTask>(&task_info_))
    task->output_fts_indexer_.reset();
  if (auto *task = std::get_if<DropFtsIndexTask>(&task_info_))
    task->output_fts_indexer_.reset();
}

Status SegmentHelper::Execute(SegmentTask::Ptr &task) {
  auto &task_info = task->task_info();
  Status s;
  if (std::holds_alternative<CompactTask>(task_info)) {
    auto &compact_task = std::get<CompactTask>(task_info);
    s = ExecuteCompactTask(compact_task);
  } else if (std::holds_alternative<CreateVectorIndexTask>(task_info)) {
    auto &create_index_task = std::get<CreateVectorIndexTask>(task_info);
    s = ExecuteCreateVectorIndexTask(create_index_task);
  } else if (std::holds_alternative<CreateScalarIndexTask>(task_info)) {
    auto &create_index_task = std::get<CreateScalarIndexTask>(task_info);
    s = ExecuteCreateScalarIndexTask(create_index_task, task->staged_index);
  } else if (std::holds_alternative<DropVectorIndexTask>(task_info)) {
    auto &drop_index_task = std::get<DropVectorIndexTask>(task_info);
    s = ExecuteDropVectorIndexTask(drop_index_task);
  } else if (std::holds_alternative<DropScalarIndexTask>(task_info)) {
    auto &drop_index_task = std::get<DropScalarIndexTask>(task_info);
    s = ExecuteDropScalarIndexTask(drop_index_task, task->staged_index);
  } else if (std::holds_alternative<CreateFtsIndexTask>(task_info)) {
    auto &fts_task = std::get<CreateFtsIndexTask>(task_info);
    s = fts_task.input_segment_->create_fts_index(
        fts_task.column_, fts_task.index_params_,
        &fts_task.output_segment_meta_, &fts_task.output_fts_indexer_,
        task->staged_index);
  } else if (std::holds_alternative<DropFtsIndexTask>(task_info)) {
    auto &fts_task = std::get<DropFtsIndexTask>(task_info);
    s = fts_task.input_segment_->drop_fts_index(
        fts_task.column_, &fts_task.output_segment_meta_,
        &fts_task.output_fts_indexer_, task->staged_index);
  } else {
    return Status::InvalidArgument("Unknown task type");
  }
  return s;
}

class RowIdFilter : public IndexFilter {
 public:
  // Copies the bitmap so callers can keep using it (e.g. share with FTS
  // reduce).
  explicit RowIdFilter(const roaring::Roaring &delete_row_id_bitmap)
      : delete_row_id_bitmap_(delete_row_id_bitmap) {}

  bool is_filtered(uint64_t id) const override {
    return delete_row_id_bitmap_.contains(id);
  }

 private:
  roaring::Roaring delete_row_id_bitmap_;
};

Status SegmentHelper::ExecuteCompactTask(CompactTask &task) {
  // input
  auto collection_path = task.collection_path_;
  auto schema = task.schema_;
  auto input_segments = task.input_segments_;
  auto filter = task.filter_;
  auto output_segment_id = task.output_segment_id_;

  // input_segments must be pre-sorted by ascending min_doc_id so the
  // shared delete_row_id_bitmap (built by FilterRecordBatch, consumed by
  // both vector and FTS reducers) is well-defined.  Guaranteed upstream by
  // SegmentManager::get_segments().
  auto columns = schema->forward_field_names();

  // make segment path
  auto output_segment_path =
      FileHelper::MakeTempSegmentPath(collection_path, output_segment_id);
  if (!FileHelper::CreateDirectory(output_segment_path)) {
    LOG_ERROR("Create directory failed: %s", output_segment_path.c_str());
    return Status::InternalError("Create directory failed: %s",
                                 output_segment_path.c_str());
  }
  // Own the temporary segment directory from creation so any early return or
  // exception cleans it up instead of accumulating orphan temp outputs.
  bool keep_output_dir = false;
  auto cleanup_output_dir = ailego::ScopeGuard::Make([&]() {
    if (keep_output_dir) {
      return;
    }
    try {
      FileHelper::RemoveDirectory(output_segment_path);
    } catch (...) {
      // Never allow cleanup to throw out of a ScopeGuard destructor.
    }
  });

  std::function<BlockID()> block_id_generator =
      [block_id = BlockID{0}]() mutable { return block_id++; };

  // iterate every doc, build forward and invert indexer
  roaring::Roaring delete_row_id_bitmap;
  uint64_t min_doc_id{std::numeric_limits<uint64_t>::max()};
  uint64_t max_doc_id{0};
  uint32_t doc_count{0};
  std::vector<BlockMeta> block_metas;
  Status s = ReduceScalar(schema, input_segments, output_segment_path, columns,
                          filter, task.forward_use_parquet_, block_id_generator,
                          &delete_row_id_bitmap, &block_metas, &min_doc_id,
                          &max_doc_id, &doc_count);
  CHECK_RETURN_STATUS(s);

  if (doc_count == 0) {
    return Status::OK();
  }

  // An empty bitmap means forward rows were retained. Leave the filter null
  // so vector merging can skip delete checks and reuse compatible indexes.
  std::shared_ptr<RowIdFilter> row_id_filter;
  if (!delete_row_id_bitmap.isEmpty()) {
    row_id_filter = std::make_shared<RowIdFilter>(delete_row_id_bitmap);
  }

  s = ReduceVectorIndex(schema, input_segments, output_segment_path,
                        row_id_filter, block_id_generator, min_doc_id,
                        max_doc_id, doc_count, task.concurrency_, &block_metas);
  CHECK_RETURN_STATUS(s);

  LOG_INFO("Compacted vector index");

  s = ReduceFts(schema, input_segments, output_segment_path,
                delete_row_id_bitmap, block_id_generator, &block_metas);
  CHECK_RETURN_STATUS(s);

  LOG_INFO("Compacted fts index");

  auto new_segment_meta = std::make_shared<SegmentMeta>();
  new_segment_meta->set_id(task.output_segment_id_);
  new_segment_meta->set_persisted_blocks(block_metas);
  std::set<std::string> indexed_vector_fields;
  for (auto &field : schema->vector_fields()) {
    indexed_vector_fields.emplace(field->name());
  }
  new_segment_meta->set_indexed_vector_fields(indexed_vector_fields);
  task.output_segment_meta_ = new_segment_meta;
  keep_output_dir = true;

  return Status::OK();
}

Status SegmentHelper::ReduceScalar(
    const CollectionSchema::Ptr schema,
    const std::vector<Segment::Ptr> &input_segments,
    const std::string &output_segment_path,
    const std::vector<std::string> &columns, const IndexFilter::Ptr &filter,
    bool forward_use_parquet, std::function<BlockID()> &block_id_generator,
    roaring::Roaring *delete_row_id_bitmap,
    std::vector<BlockMeta> *output_block_metas, uint64_t *min_doc_id,
    uint64_t *max_doc_id, uint32_t *doc_count) {
  // forward
  auto forward_block_id = block_id_generator();
  auto forward_path = FileHelper::MakeForwardBlockPath(
      output_segment_path, forward_block_id, forward_use_parquet);

  std::shared_ptr<ForwardWriter> forward_writer;
  if (forward_use_parquet) {
    forward_writer = ForwardWriter::CreateParquetWriter(forward_path);
  } else {
    forward_writer = ForwardWriter::CreateArrowIPCWriter(forward_path);
  }

  // invert index
  auto all_fields = schema->fields();
  std::vector<FieldSchema> invert_fields;
  std::vector<std::string> invert_field_names;
  for (auto &field : all_fields) {
    if (!field->is_vector_field()) {
      if (field->index_params() &&
          field->index_params()->type() == IndexType::INVERT) {
        invert_fields.push_back(*field);
        invert_field_names.push_back(field->name());
      }
    }
  }
  InvertedIndexer::Ptr invert_indexer;
  BlockID invert_block_id{0};
  if (invert_fields.size() > 0) {
    invert_block_id = block_id_generator();
    auto invert_path =
        FileHelper::MakeInvertIndexPath(output_segment_path, invert_block_id);
    invert_indexer = InvertedIndexer::CreateAndOpen(schema->name(), invert_path,
                                                    true, invert_fields, false);
    if (invert_indexer == nullptr) {
      return Status::InternalError("Open invert indexer failed");
    }
  }

  uint32_t row_id_offset{0U};
  *doc_count = 0;

  std::vector<std::string> all_reduce_columns{GLOBAL_DOC_ID, USER_ID};
  for (auto &column : columns) {
    all_reduce_columns.push_back(column);
  }

  for (auto &segment : input_segments) {
    auto reader = segment->scan(all_reduce_columns);
    if (reader == nullptr) {
      return Status::InternalError("scan segment failed");
    }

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

      if (batch_value->num_rows() == 0) continue;

      std::shared_ptr<arrow::RecordBatch> filtered_batch;
      auto as =
          FilterRecordBatch(batch_value, filter, row_id_offset, &filtered_batch,
                            delete_row_id_bitmap, min_doc_id, max_doc_id);
      if (!as.ok()) {
        return Status::InternalError("filter record batch failed: ",
                                     as.message());
      }

      row_id_offset += batch_value->num_rows();

      if (!filtered_batch || filtered_batch->num_rows() == 0) {
        continue;
      }

      // forward
      as = forward_writer->insert_batch(filtered_batch);
      if (!as.ok()) {
        return Status::InternalError("writer insert failed: ", as.message());
      }

      // invert index
      if (invert_indexer) {
        auto s = ReduceScalarIndex(invert_indexer, filtered_batch, *doc_count);
        CHECK_RETURN_STATUS(s);
      }

      *doc_count += filtered_batch->num_rows();
    }
  }

  if (*doc_count == 0) {
    // no docs
    return Status::OK();
  }

  // flush forward
  auto as = forward_writer->finalize();
  if (!as.ok()) {
    return Status::InternalError("writer finalize failed: ", as.message());
  }

  BlockMeta forward_meta;
  forward_meta.set_id(forward_block_id);
  forward_meta.set_type(BlockType::SCALAR);
  forward_meta.set_min_doc_id(*min_doc_id);
  forward_meta.set_max_doc_id(*max_doc_id);
  forward_meta.set_doc_count(*doc_count);
  forward_meta.set_columns(all_reduce_columns);

  output_block_metas->push_back(forward_meta);

  if (invert_indexer) {
    auto s = invert_indexer->flush();
    CHECK_RETURN_STATUS(s);

    s = invert_indexer->seal();
    CHECK_RETURN_STATUS(s);

    BlockMeta meta;
    meta.set_id(invert_block_id);
    meta.set_type(BlockType::SCALAR_INDEX);
    meta.set_columns(invert_field_names);

    output_block_metas->push_back(meta);
  }

  LOG_INFO("Compacted scalar and scalar index");

  return Status::OK();
}

Status SegmentHelper::RebuildWritingIndexes(
    const CollectionSchema &schema, const SegmentMeta &meta,
    const std::string &segment_path,
    const std::vector<BaseForwardStore::Ptr> &stores, size_t row_count) {
  const auto inverted = schema.invert_fields();
  const auto text = schema.fts_fields();
  if (row_count > std::numeric_limits<uint32_t>::max()) {
    return ResourceExhausted();
  }

  // Only the current writing segment can have a pending WAL. Its forward
  // stores are full-width row batches, in physical order, including deletions.
  //
  // Constraint (FTS external dictionaries): WAL-recovery rebuild re-tokenizes
  // committed writing-segment text using the active tokenizer/dictionary
  // configuration. Collections with external FTS dictionaries must keep
  // tokenizer resources consistent across the index lifecycle; changing them
  // may alter retrieval results after WAL recovery.
  std::string scalar_path, fts_path;
  for (const auto &block : meta.persisted_blocks()) {
    if (block.type() == BlockType::SCALAR_INDEX) {
      if (!scalar_path.empty())
        return Status::InternalError("Duplicate inverted index");
      scalar_path = FileHelper::MakeInvertIndexPath(segment_path, block.id());
    } else if (block.type() == BlockType::FTS_INDEX) {
      if (!fts_path.empty())
        return Status::InternalError("Duplicate FTS index");
      fts_path = FileHelper::MakeFtsIndexPath(segment_path, block.id());
    }
  }
  if (scalar_path.empty() != inverted.empty() ||
      fts_path.empty() != text.empty()) {
    return Status::InternalError("Writing index blocks do not match schema");
  }

  if (inverted.empty() && text.empty()) return Status::OK();

  const std::string scalar_tmp =
      scalar_path.empty() ? std::string() : scalar_path + ".recover.tmp";
  const std::string fts_tmp =
      fts_path.empty() ? std::string() : fts_path + ".recover.tmp";

  // A previous attempt may have stopped between the two renames. The
  // committed forward blocks and WAL remain available throughout recovery.
  for (const auto *tmp : {&scalar_tmp, &fts_tmp}) {
    if (!tmp->empty() && !segment_detail::RemoveAndConfirm(*tmp, true)) {
      return Status::InternalError("Cannot clear recovery directory ", *tmp);
    }
  }

  std::vector<FieldSchema> fields;
  std::vector<std::string> columns;
  for (const auto &field : inverted) {
    fields.push_back(*field);
    columns.push_back(field->name());
  }
  for (const auto &field : text) columns.push_back(field->name());
  arrow::FieldVector expected;
  for (const auto &field : fields) {
    std::shared_ptr<arrow::Field> column;
    auto result = ConvertFieldSchemaToArrowField(&field, &column);
    if (!result.ok()) return Status::NotSupported(result.message());
    expected.push_back(std::move(column));
  }
  InvertedIndexer::Ptr scalar;
  FtsIndexer::Ptr fts;
  bool clean_scalar_tmp = false;
  bool clean_fts_tmp = false;
  // Release any open RocksDB handles before removing temporary directories
  // created in this attempt. Installed live directories are never removed.
  AILEGO_DEFER([&]() {
    try {
      if (clean_scalar_tmp) {
        scalar.reset();
        FileHelper::RemoveDirectory(scalar_tmp);
      }
      if (clean_fts_tmp) {
        fts.reset();
        FileHelper::RemoveDirectory(fts_tmp);
      }
    } catch (...) {
    }
  });
  if (!inverted.empty()) {
    clean_scalar_tmp = true;
    scalar = InvertedIndexer::CreateAndOpen(schema.name(), scalar_tmp, true,
                                            fields, false);
    if (!scalar)
      return Status::InternalError("Cannot create recovery inverted index");
    for (const auto &field : inverted) {
      if (!(*scalar)[field->name()]) {
        return Status::InternalError("Missing inverted field ", field->name());
      }
    }
  }
  if (!text.empty()) {
    clean_fts_tmp = true;
    fts = FtsIndexer::CreateAndOpen(fts_tmp, text, true);
    if (!fts) return Status::InternalError("Cannot create recovery FTS index");
    for (const auto &field : text) {
      if (!fts->has_field(field->name())) {
        return Status::InternalError("Missing FTS field ", field->name());
      }
    }
  }

  size_t offset = 0;
  for (const auto &store : stores) {
    auto reader = store->scan(columns);
    if (!reader)
      return Status::InternalError("Cannot scan committed index fields");
    while (true) {
      std::shared_ptr<arrow::RecordBatch> batch;
      auto read = reader->ReadNext(&batch);
      if (!read.ok())
        return Status::InternalError("Index recovery scan: ", read.message());
      if (!batch) break;
      const auto rows = static_cast<size_t>(batch->num_rows());
      if (rows > row_count - offset)
        return Status::InternalError("Too many recovery rows");
      for (const auto &field : expected) {
        auto column = batch->GetColumnByName(field->name());
        if (!column || !column->type()->Equals(field->type())) {
          return Status::InternalError(
              "Missing or incompatible recovery field ", field->name());
        }
      }
      if (scalar) {
        auto s =
            ReduceScalarIndex(scalar, batch, static_cast<uint32_t>(offset));
        CHECK_RETURN_STATUS(s);
      }
      for (const auto &field : text) {
        const auto &name = field->name();
        auto column = batch->GetColumnByName(name);
        if (!column || column->type_id() != arrow::Type::STRING) {
          return Status::InternalError("Invalid recovery FTS type for ", name);
        }
        auto values = std::static_pointer_cast<arrow::StringArray>(column);
        for (int64_t row = 0; row < batch->num_rows(); ++row) {
          // Empty strings still contribute to BM25 document statistics.
          if (values->IsNull(row)) continue;
          auto s = fts->insert(name, static_cast<uint32_t>(offset + row),
                               values->GetString(row));
          CHECK_RETURN_STATUS(s);
        }
      }
      offset += rows;
    }
  }
  if (offset != row_count)
    return Status::InternalError("Missing recovery rows");

  // A zero-row prefix also needs fresh, empty indexes. Release every RocksDB
  // handle before removing or renaming directories (in particular on Windows).
  if (scalar) {
    auto s = scalar->flush();
    CHECK_RETURN_STATUS(s);
    s = scalar->close();
    CHECK_RETURN_STATUS(s);
    scalar.reset();
  }
  if (fts) {
    auto s = fts->flush();
    CHECK_RETURN_STATUS(s);
    s = fts->close();
    CHECK_RETURN_STATUS(s);
    fts.reset();
  }
  if (!scalar_path.empty()) {
    if (!segment_detail::RemoveAndConfirm(scalar_path, true) ||
        !FileHelper::MoveDirectory(scalar_tmp, scalar_path)) {
      return Status::InternalError("Cannot install recovered index ",
                                   scalar_path);
    }
    clean_scalar_tmp = false;
  }
  if (!fts_path.empty()) {
    if (!segment_detail::RemoveAndConfirm(fts_path, true) ||
        !FileHelper::MoveDirectory(fts_tmp, fts_path)) {
      return Status::InternalError("Cannot install recovered index ", fts_path);
    }
    clean_fts_tmp = false;
  }
  return Status::OK();
}

Status SegmentHelper::ReduceScalarIndex(
    InvertedIndexer::Ptr invert_indexer,
    const std::shared_ptr<arrow::RecordBatch> &batch, uint32_t doc_id_offset) {
  auto a_schema = batch->schema();
  int num_columns = batch->num_columns();

  for (int i = 0; i < num_columns; ++i) {
    auto field = a_schema->field(i);
    auto column_name = field->name();

    auto indexer = (*invert_indexer)[column_name];
    if (!indexer) {
      continue;
    }

    auto array = batch->column(i);
    auto type_id = field->type()->id();

    Status s;

    switch (type_id) {
      case arrow::Type::BOOL: {
        auto typed_array = std::static_pointer_cast<arrow::BooleanArray>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            bool value = typed_array->Value(j);
            s = indexer->insert(j + doc_id_offset, value);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::INT32: {
        auto typed_array = std::static_pointer_cast<arrow::Int32Array>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            int32_t value = typed_array->Value(j);
            std::string value_str(reinterpret_cast<const char *>(&value),
                                  sizeof(value));
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::INT64: {
        auto typed_array = std::static_pointer_cast<arrow::Int64Array>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            int64_t value = typed_array->Value(j);
            std::string value_str(reinterpret_cast<const char *>(&value),
                                  sizeof(value));
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::UINT32: {
        auto typed_array = std::static_pointer_cast<arrow::UInt32Array>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            uint32_t value = typed_array->Value(j);
            std::string value_str(reinterpret_cast<const char *>(&value),
                                  sizeof(value));
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::UINT64: {
        auto typed_array = std::static_pointer_cast<arrow::UInt64Array>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            uint64_t value = typed_array->Value(j);
            std::string value_str(reinterpret_cast<const char *>(&value),
                                  sizeof(value));
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::FLOAT: {
        auto typed_array = std::static_pointer_cast<arrow::FloatArray>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            float value = typed_array->Value(j);
            std::string value_str(reinterpret_cast<const char *>(&value),
                                  sizeof(value));
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::DOUBLE: {
        auto typed_array = std::static_pointer_cast<arrow::DoubleArray>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            double value = typed_array->Value(j);
            std::string value_str(reinterpret_cast<const char *>(&value),
                                  sizeof(value));
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::BINARY:
      case arrow::Type::STRING: {
        auto typed_array = std::static_pointer_cast<arrow::BinaryArray>(array);
        for (int64_t j = 0; j < typed_array->length(); ++j) {
          if (!typed_array->IsNull(j)) {
            std::string value_str = typed_array->GetString(j);
            s = indexer->insert(j + doc_id_offset, value_str);
            CHECK_RETURN_STATUS(s);
          } else {
            s = indexer->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
          }
        }
        break;
      }
      case arrow::Type::LIST: {
        auto list_array = std::static_pointer_cast<arrow::ListArray>(array);
        auto value_array = list_array->values();
        auto value_type_id = value_array->type()->id();

        auto offset_array = list_array->offsets();
        auto typed_offsets =
            std::static_pointer_cast<arrow::Int32Array>(offset_array);

        for (int64_t j = 0; j < list_array->length(); ++j) {
          if (list_array->IsNull(j)) {
            s = (*invert_indexer)[column_name]->insert_null(j + doc_id_offset);
            CHECK_RETURN_STATUS(s);
            continue;
          }

          int32_t start_offset = typed_offsets->Value(j);
          int32_t end_offset = typed_offsets->Value(j + 1);

          switch (value_type_id) {
            case arrow::Type::BOOL: {
              std::vector<bool> values;
              auto typed =
                  std::static_pointer_cast<arrow::BooleanArray>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  values.push_back(typed->Value(k));
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::INT32: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::Int32Array>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  int32_t value = typed->Value(k);
                  std::string value_str(reinterpret_cast<const char *>(&value),
                                        sizeof(value));
                  values.push_back(value_str);
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::INT64: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::Int64Array>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  int64_t value = typed->Value(k);
                  std::string value_str(reinterpret_cast<const char *>(&value),
                                        sizeof(value));
                  values.push_back(value_str);
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::UINT32: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::UInt32Array>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  uint32_t value = typed->Value(k);
                  std::string value_str(reinterpret_cast<const char *>(&value),
                                        sizeof(value));
                  values.push_back(value_str);
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::UINT64: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::UInt64Array>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  uint64_t value = typed->Value(k);
                  std::string value_str(reinterpret_cast<const char *>(&value),
                                        sizeof(value));
                  values.push_back(value_str);
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::FLOAT: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::FloatArray>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  float value = typed->Value(k);
                  std::string value_str(reinterpret_cast<const char *>(&value),
                                        sizeof(value));
                  values.push_back(value_str);
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::DOUBLE: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::DoubleArray>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  double value = typed->Value(k);
                  std::string value_str(reinterpret_cast<const char *>(&value),
                                        sizeof(value));
                  values.push_back(value_str);
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            case arrow::Type::BINARY:
            case arrow::Type::STRING: {
              std::vector<std::string> values;
              auto typed =
                  std::static_pointer_cast<arrow::BinaryArray>(value_array);
              for (int32_t k = start_offset; k < end_offset; ++k) {
                if (typed->IsValid(k)) {
                  values.push_back(typed->GetString(k));
                }
              }
              s = (*invert_indexer)[column_name]->insert(j + doc_id_offset,
                                                         values);
              CHECK_RETURN_STATUS(s);
              break;
            }
            default:
              return Status::NotSupported("Unsupported list element type ",
                                          value_array->type()->ToString(),
                                          " for index ", column_name);
          }
        }
        break;
      }
      default:
        return Status::NotSupported("Unsupported type ",
                                    field->type()->ToString(), " for index ",
                                    column_name);
    }
  }

  return Status::OK();
}

Status SegmentHelper::ReduceVectorIndex(
    const CollectionSchema::Ptr schema,
    const std::vector<Segment::Ptr> &input_segments,
    const std::string &output_segment_path, const IndexFilter::Ptr &filter,
    std::function<BlockID()> &block_id_generator, uint64_t min_doc_id,
    uint64_t max_doc_id, uint32_t doc_count, int concurrency,
    std::vector<BlockMeta> *output_block_metas) {
  Status s;

  // vector
  auto vector_fields = schema->vector_fields();
  for (auto &field : vector_fields) {
    auto vector_index_params =
        std::dynamic_pointer_cast<VectorIndexParams>(field->index_params());

    using FetchIndexersFn =
        std::vector<VectorColumnIndexer::Ptr> (Segment::*)(const std::string &)
            const;
    auto collect_merge_indexers = [&](FetchIndexersFn fetch) {
      std::vector<VectorColumnIndexer::Ptr> source_indexers;
      for (const auto &seg : input_segments) {
        auto seg_indexers = (seg.get()->*fetch)(field->name());
        source_indexers.insert(source_indexers.end(), seg_indexers.begin(),
                               seg_indexers.end());
      }
      return source_indexers;
    };

    auto vector_block_id = block_id_generator();
    if (vector_index_params->quantize_type() == QuantizeType::UNDEFINED) {
      auto vector_index_path = FileHelper::MakeVectorIndexPath(
          output_segment_path, field->name(), vector_block_id);

      s = MergeWithOptionalReuse(
          vector_index_path, *field,
          collect_merge_indexers(&Segment::get_vector_indexer), filter,
          concurrency, nullptr);
      CHECK_RETURN_STATUS(s);

      BlockMeta new_block_meta;
      new_block_meta.set_id(vector_block_id);
      new_block_meta.set_type(BlockType::VECTOR_INDEX);
      new_block_meta.set_columns({field->name()});
      new_block_meta.set_min_doc_id(min_doc_id);
      new_block_meta.set_max_doc_id(max_doc_id);
      new_block_meta.set_doc_count(doc_count);

      output_block_metas->push_back(new_block_meta);
    } else {
      auto vector_index_path = FileHelper::MakeVectorIndexPath(
          output_segment_path, field->name(), vector_block_id);

      auto field_without_quantize = std::make_shared<FieldSchema>(*field);
      field_without_quantize->set_index_params(MakeDefaultVectorIndexParams(
          vector_index_params->metric_type(),
          vector_index_params->use_flat_contiguous_memory(),
          segment_detail::FlatStorageDataTypeForField(
              field->data_type(), vector_index_params->flat_data_type())));

      VectorColumnIndexer::Ptr vector_indexer;
      s = MergeWithOptionalReuse(
          vector_index_path, *field_without_quantize,
          collect_merge_indexers(&Segment::get_vector_indexer), filter,
          concurrency,
          vector_index_params->type() == IndexType::IVF ? nullptr
                                                        : &vector_indexer);
      CHECK_RETURN_STATUS(s);

      // IVF trains from the input segments' quantized indexers, not this new
      // raw Flat. Flush and close it inside MergeWithOptionalReuse so its
      // storage does not overlap the IVF training and dump working sets.
      // HNSW_RABITQ training relies on the raw provider held by the flat
      // indexer, so its Close() is deferred until after the quantize indexer
      // is written.
      core::IndexProvider::Pointer raw_vector_provider;
      if (vector_index_params->type() == IndexType::HNSW_RABITQ) {
        raw_vector_provider = vector_indexer->create_index_provider();
      }

      std::shared_ptr<FieldSchema> field_for_quantize;
      s = PrepareQuantizeField(*field, raw_vector_provider,
                               &field_for_quantize);
      CHECK_RETURN_STATUS(s);

      BlockMeta new_block_meta;
      new_block_meta.set_id(vector_block_id);
      new_block_meta.set_type(BlockType::VECTOR_INDEX);
      new_block_meta.set_columns({field->name()});
      new_block_meta.set_min_doc_id(min_doc_id);
      new_block_meta.set_max_doc_id(max_doc_id);
      new_block_meta.set_doc_count(doc_count);
      output_block_metas->push_back(new_block_meta);

      // create quantize index
      auto vector_quan_block_id = block_id_generator();

      auto vector_quan_index_path = FileHelper::MakeQuantizeVectorIndexPath(
          output_segment_path, field->name(), vector_quan_block_id);

      // Per-record quantizers can concatenate the payloads produced during
      // insert. Quantizers requiring full-dataset training must consume the
      // raw Flat sources and train again for the merged segment.
      auto quant_merge_sources =
          segment_detail::CanReuseInsertTimeQuantizedVectors(
              *vector_index_params)
              ? collect_merge_indexers(&Segment::get_quant_vector_indexer)
              : collect_merge_indexers(&Segment::get_vector_indexer);

      s = MergeWithOptionalReuse(vector_quan_index_path, *field_for_quantize,
                                 quant_merge_sources, filter, concurrency,
                                 nullptr);
      CHECK_RETURN_STATUS(s);

      if (vector_indexer != nullptr) {
        s = vector_indexer->close();
        CHECK_RETURN_STATUS(s);
      }

      new_block_meta.set_id(vector_quan_block_id);
      new_block_meta.set_type(BlockType::VECTOR_INDEX_QUANTIZE);
      new_block_meta.set_columns({field->name()});
      new_block_meta.set_min_doc_id(min_doc_id);
      new_block_meta.set_max_doc_id(max_doc_id);
      new_block_meta.set_doc_count(doc_count);
      output_block_metas->push_back(new_block_meta);
    }
  }

  return Status::OK();
}

namespace {

// Only the first indexer's file is reused as the merge base; the remaining
// indexers are merged in via Merge(). Reuse is restricted to streaming
// indexes (HNSW, FLAT). Builder-rebuild indexes (IVF, VAMANA) and HNSW_RABITQ,
// IVF_RABITQ fall back to the full-rebuild merge.
bool CanReuseFirstIndexer(const std::vector<VectorColumnIndexer::Ptr> &indexers,
                          const FieldSchema &output_field,
                          const IndexFilter::Ptr &filter) {
  if (filter != nullptr || indexers.empty()) {
    return false;
  }
  if (output_field.index_type() != IndexType::HNSW &&
      output_field.index_type() != IndexType::FLAT) {
    return false;
  }
  const auto &first_field = indexers.front()->field_schema();
  if (first_field.index_type() != output_field.index_type()) {
    return false;
  }

  // When creating a quantized column, the fp32 indexers will be merged into a
  // quantized vector indexer.
  auto quantize_type_of = [](const FieldSchema &f) {
    auto params =
        std::dynamic_pointer_cast<VectorIndexParams>(f.index_params());
    return params ? params->quantize_type() : QuantizeType::UNDEFINED;
  };
  if (quantize_type_of(output_field) == QuantizeType::PQ) {
    const auto &first =
        static_cast<const VectorIndexParams &>(*first_field.index_params());
    const auto &output =
        static_cast<const VectorIndexParams &>(*output_field.index_params());
    if (first.metric_type() != output.metric_type() ||
        first.quantizer_param() != output.quantizer_param())
      return false;
  }
  return quantize_type_of(first_field) == quantize_type_of(output_field);
}

}  // namespace

Status SegmentHelper::MergeWithOptionalReuse(
    const std::string &output_index_path, const FieldSchema &index_field,
    std::vector<VectorColumnIndexer::Ptr> source_indexers,
    const IndexFilter::Ptr &filter, int concurrency,
    VectorColumnIndexer::Ptr *merged_indexer) {
  vector_column_params::MergeOptions merge_options;
  if (concurrency == 0) {
    merge_options.pool = GlobalResource::Instance().optimize_thread_pool();
    merge_options.write_concurrency =
        static_cast<uint32_t>(merge_options.pool->count());
  } else {
    merge_options.write_concurrency = concurrency;
  }
  auto vector_indexer =
      std::make_shared<VectorColumnIndexer>(output_index_path, index_field);
  bool reused_base_index = false;
  Status s;

  if (CanReuseFirstIndexer(source_indexers, index_field, filter)) {
    const auto &first_indexer = source_indexers.front();
    LOG_INFO(
        "Reusing first indexer as merge base. "
        "field[%s] src[%s] dst[%s] tail_indexers[%zu]",
        index_field.name().c_str(), first_indexer->index_file_path().c_str(),
        output_index_path.c_str(), source_indexers.size() - 1);
    if (FileHelper::CopyFile(first_indexer->index_file_path(),
                             output_index_path)) {
      // Open the copied file in-place (create_new=false).
      s = vector_indexer->open(vector_column_params::ReadOptions{true, false});
      CHECK_RETURN_STATUS(s);

      source_indexers.erase(source_indexers.begin());
      s = vector_indexer->merge(source_indexers, filter, merge_options);
      CHECK_RETURN_STATUS(s);
      reused_base_index = true;
    } else {
      LOG_WARN("Failed to copy %s to %s; falling back to full rebuild",
               first_indexer->index_file_path().c_str(),
               output_index_path.c_str());
    }
  }

  if (!reused_base_index) {
    s = vector_indexer->open(vector_column_params::ReadOptions{true, true});
    CHECK_RETURN_STATUS(s);

    s = vector_indexer->merge(source_indexers, filter, merge_options);
    CHECK_RETURN_STATUS(s);
  }

  s = vector_indexer->flush();
  CHECK_RETURN_STATUS(s);
  if (merged_indexer != nullptr) {
    *merged_indexer = vector_indexer;
  } else {
    s = vector_indexer->close();
    CHECK_RETURN_STATUS(s);
  }
  return Status::OK();
}

Status SegmentHelper::PrepareQuantizeField(
    const FieldSchema &field,
    const core::IndexProvider::Pointer &raw_vector_provider,
    std::shared_ptr<FieldSchema> *out_field) {
  auto vector_index_params =
      std::dynamic_pointer_cast<VectorIndexParams>(field.index_params());
  if (!vector_index_params) {
    return Status::InvalidArgument("field is not a vector field");
  }

  auto field_clone = std::make_shared<FieldSchema>(field);

  if (vector_index_params->quantize_type() != QuantizeType::RABITQ) {
    *out_field = field_clone;
    return Status::OK();
  }

#if !RABITQ_SUPPORTED
  (void)raw_vector_provider;
  return Status::NotSupported(core::kRabitqUnsupportedPlatform);
#else
  if (vector_index_params->type() == IndexType::IVF_RABITQ) {
    *out_field = field_clone;
    return Status::OK();
  }

  if (raw_vector_provider == nullptr) {
    return Status::InvalidArgument(
        "raw_vector_provider is required for RABITQ training");
  }

  auto rabitq_params = std::dynamic_pointer_cast<HnswRabitqIndexParams>(
      vector_index_params->clone());
  if (!rabitq_params) {
    return Status::InternalError("Expect HnswRabitqIndexParams");
  }

  auto converter = core::IndexFactory::CreateConverter("RabitqConverter");
  if (!converter) {
    return Status::NotSupported("RabitqConverter not found");
  }
  core::IndexMeta index_meta;
  index_meta.set_meta(
      ProximaEngineHelper::convert_to_engine_data_type(field.data_type())
          .value(),
      field.dimension());
  index_meta.set_metric(core_interface::Index::get_metric_name(
                            ProximaEngineHelper::convert_to_engine_metric_type(
                                vector_index_params->metric_type())
                                .value(),
                            false),
                        0, ailego::Params{});
  ailego::Params converter_params;
  converter_params.set(core::PARAM_RABITQ_TOTAL_BITS,
                       rabitq_params->total_bits());
  converter_params.set(core::PARAM_RABITQ_NUM_CLUSTERS,
                       rabitq_params->num_clusters());
  converter_params.set(core::PARAM_RABITQ_SAMPLE_COUNT,
                       rabitq_params->sample_count());
  if (int ret = converter->init(index_meta, converter_params); ret != 0) {
    return Status::InternalError("Failed to init rabitq converter:", ret);
  }
  if (int ret = converter->train(raw_vector_provider); ret != 0) {
    return Status::InternalError("Failed to train rabitq converter:", ret);
  }
  core::IndexReformer::Pointer reformer;
  if (int ret = converter->to_reformer(&reformer); ret != 0) {
    return Status::InternalError("Failed to to get rabitq reformer:", ret);
  }
  rabitq_params->set_rabitq_reformer(reformer);
  rabitq_params->set_raw_vector_provider(raw_vector_provider);

  field_clone->set_index_params(rabitq_params);
  *out_field = field_clone;
  return Status::OK();
#endif
}

arrow::Status SegmentHelper::FilterRecordBatch(
    const std::shared_ptr<arrow::RecordBatch> &batch,
    const IndexFilter::Ptr filter, uint32_t row_id_offset,
    std::shared_ptr<arrow::RecordBatch> *filterd,
    roaring::Roaring *delete_row_id_bitmap, uint64_t *min_doc_id,
    uint64_t *max_doc_id) {
  if (!filter) {
    *filterd = batch;
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
      // column 0 is doc_id
      auto result = batch->column(0)->GetScalar(i);
      if (!result.ok()) {
        return result.status();
      }
      uint64_t doc_id =
          std::dynamic_pointer_cast<arrow::UInt64Scalar>(*result)->value;
      *min_doc_id = std::min(*min_doc_id, doc_id);
      *max_doc_id = std::max(*max_doc_id, doc_id);
    }
    return arrow::Status::OK();
  }

  std::vector<uint64_t> selected_indices;
  for (int64_t i = 0; i < batch->num_rows(); ++i) {
    auto result = batch->column(0)->GetScalar(i);
    if (!result.ok()) {
      return result.status();
    }
    uint64_t doc_id =
        std::dynamic_pointer_cast<arrow::UInt64Scalar>(*result)->value;
    if (!filter->is_filtered(doc_id)) {
      selected_indices.push_back(i);
      *min_doc_id = std::min(*min_doc_id, doc_id);
      *max_doc_id = std::max(*max_doc_id, doc_id);
    } else {
      delete_row_id_bitmap->add(i + row_id_offset);
    }
  }

  if (selected_indices.empty()) {
    return arrow::Status::OK();
  }

  arrow::UInt64Builder builder;
  ARROW_RETURN_NOT_OK(builder.AppendValues(selected_indices));
  std::shared_ptr<arrow::Array> selection_array;
  ARROW_RETURN_NOT_OK(builder.Finish(&selection_array));

  std::vector<std::shared_ptr<arrow::Array>> filtered_columns;
  for (int i = 0; i < batch->num_columns(); ++i) {
    arrow::Datum out;
    ARROW_ASSIGN_OR_RAISE(
        out, arrow::compute::Take(batch->column(i), selection_array));
    filtered_columns.push_back(out.make_array());
  }

  auto filtered_batch = arrow::RecordBatch::Make(
      batch->schema(), static_cast<int64_t>(selected_indices.size()),
      filtered_columns);

  *filterd = filtered_batch;

  return arrow::Status::OK();
}

Status SegmentHelper::ReduceFts(const CollectionSchema::Ptr &schema,
                                const std::vector<Segment::Ptr> &input_segments,
                                const std::string &output_segment_path,
                                const roaring::Roaring &delete_row_id_bitmap,
                                std::function<BlockID()> &block_id_generator,
                                std::vector<BlockMeta> *output_block_metas) {
  if (!schema->has_fts_field()) {
    return Status::OK();
  }
  if (input_segments.empty()) {
    return Status::OK();
  }

  auto fts_fields = schema->fts_fields();

  auto fts_block_id = block_id_generator();

  // Build the destination FTS RocksDB with the post-dump CF layout:
  // postings + positions per field, plus the shared stat CF.  Side CFs
  // ($TF/$MAX_TF/$DOC_LEN) are skipped — the reducer writes BitPacked
  // directly, matching the immutable-segment shape after
  // convert_postings_to_bitpacked().
  auto dst_fts_path =
      FileHelper::MakeFtsIndexPath(output_segment_path, fts_block_id);
  std::vector<std::string> cf_names;
  std::unordered_map<std::string, std::shared_ptr<rocksdb::MergeOperator>>
      per_cf_merge_ops;
  for (const auto &field : fts_fields) {
    const auto &name = field->name();
    cf_names.push_back(name);
    cf_names.push_back(name + kFtsPositionsSuffix);
    per_cf_merge_ops[name] = std::make_shared<fts::FtsPostingsMerge>();
  }
  cf_names.push_back(kFtsStatCfName);

  auto dst_ctx = std::make_shared<RocksdbContext>();
  Status s = dst_ctx->create(
      RocksdbContext::Args{dst_fts_path, cf_names, nullptr, per_cf_merge_ops,
                           /*enable_hash_skiplist=*/true});
  if (!s.ok()) {
    LOG_ERROR("ReduceFts: create destination FTS RocksDB failed at [%s]: %s",
              dst_fts_path.c_str(), s.message().c_str());
    return s;
  }

  // Feed segments in caller's order — matches the scan order
  // delete_row_id_bitmap is keyed by.
  auto *dst_stat_cf = dst_ctx->get_cf(kFtsStatCfName);
  for (const auto &field : fts_fields) {
    const auto &name = field->name();
    auto *dst_postings_cf = dst_ctx->get_cf(name);
    auto *dst_positions_cf = dst_ctx->get_cf(name + kFtsPositionsSuffix);

    fts::FtsRocksdbReducer reducer;
    auto init_ret = reducer.init(name, dst_ctx.get(), dst_postings_cf,
                                 dst_positions_cf, dst_stat_cf);
    if (!init_ret) {
      auto err = init_ret.error();
      LOG_ERROR("ReduceFts: reducer.init failed. field[%s] err[%s]",
                name.c_str(), err.message().c_str());
      (void)dst_ctx->close();
      return err;
    }

    for (auto &seg : input_segments) {
      auto src_indexer = seg->get_fts_indexer(name);
      if (!src_indexer) {
        auto err = Status::InternalError(
            "ReduceFts: source segment missing FTS indexer. segment_id=",
            seg->id(), " field=", name);
        LOG_ERROR("%s", err.message().c_str());
        (void)dst_ctx->close();
        return err;
      }
      fts::FtsSegmentStats stats{seg->meta()->min_doc_id(),
                                 seg->meta()->max_doc_id(),
                                 seg->meta()->doc_count()};
      auto feed_ret =
          reducer.feed(stats, src_indexer->ctx(), src_indexer->postings_cf(),
                       src_indexer->positions_cf());
      if (!feed_ret) {
        auto err = feed_ret.error();
        LOG_ERROR("ReduceFts: reducer.feed failed. field[%s] err[%s]",
                  name.c_str(), err.message().c_str());
        (void)dst_ctx->close();
        return err;
      }
    }

    auto reduce_ret = reducer.reduce(delete_row_id_bitmap);
    if (!reduce_ret) {
      auto err = reduce_ret.error();
      LOG_ERROR("ReduceFts: reducer.reduce failed. field[%s] err[%s]",
                name.c_str(), err.message().c_str());
      (void)dst_ctx->close();
      return err;
    }
    (void)reducer.cleanup();
  }

  s = dst_ctx->flush();
  if (!s.ok()) {
    LOG_ERROR("ReduceFts: flush destination FTS RocksDB failed: %s",
              s.message().c_str());
    (void)dst_ctx->close();
    return s;
  }
  s = dst_ctx->close();
  if (!s.ok()) {
    LOG_ERROR("ReduceFts: close destination FTS RocksDB failed: %s",
              s.message().c_str());
    return s;
  }

  BlockMeta fts_block;
  fts_block.set_id(fts_block_id);
  fts_block.set_type(BlockType::FTS_INDEX);
  output_block_metas->push_back(fts_block);

  return Status::OK();
}

Status SegmentHelper::ExecuteCreateVectorIndexTask(
    CreateVectorIndexTask &task) {
  if (task.column_to_build_vector_index_ == "") {
    return task.input_segment_->create_all_vector_indexes(
        task.concurrency_, &task.output_segment_meta_,
        &task.output_vector_indexers_, &task.output_quant_vector_indexers_);
  } else {
    return task.input_segment_->create_vector_index(
        task.column_to_build_vector_index_, task.index_params_,
        task.concurrency_, &task.output_segment_meta_,
        &task.output_vector_indexers_, &task.output_quant_vector_indexers_);
  }
}

Status SegmentHelper::ExecuteCreateScalarIndexTask(
    CreateScalarIndexTask &task, segment_detail::IndexStage &stage) {
  return task.input_segment_->create_scalar_index(
      task.columns_to_build_scalar_index_, task.index_params_,
      &task.output_segment_meta_, &task.output_scalar_indexer_, stage);
}

Status SegmentHelper::ExecuteDropVectorIndexTask(DropVectorIndexTask &task) {
  return task.input_segment_->drop_vector_index(
      task.column_to_drop_vector_index_, &task.output_segment_meta_,
      &task.output_vector_indexers_);
}

Status SegmentHelper::ExecuteDropScalarIndexTask(
    DropScalarIndexTask &task, segment_detail::IndexStage &stage) {
  return task.input_segment_->drop_scalar_index(
      task.columns_to_drop_scalar_index_, &task.output_segment_meta_,
      &task.output_scalar_indexer_, stage);
}

}  // namespace zvec
