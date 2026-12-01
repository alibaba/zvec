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
#include "vector_column_indexer.h"
#include <algorithm>
#include <mutex>
#include <roaring64map.hh>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/core/interface/index_factory.h>
#include <zvec/db/status.h>
#include "db/common/file_helper.h"
#include "engine_helper.hpp"


namespace zvec {

Status VectorColumnIndexer::open(
    const vector_column_params::ReadOptions &read_options) {
  std::unique_lock search_lock(search_mutex_);
  std::unique_lock lock(nulls_mutex_);
  if (index != nullptr) {
    return Status::InvalidArgument("Index already opened");
  }
  use_mmap_ = read_options.use_mmap;

  // TODO: pass read_options to proxima index
  if (engine_name_ == "proxima") {
    // The bitmap identifies an all-NULL Flat backing before core opens it.
    if (!read_options.create_new) {
      auto status = load_nulls(read_options);
      if (!status.ok()) return status;
    }
    auto status = create_proxima_index(read_options, !read_options.create_new);
    if (!status.ok()) return status;
    if (read_options.create_new) {
      status = load_nulls(read_options);
    } else if (legacy_without_validity_) {
      status = load_legacy_nulls(read_options.row_count);
    } else if (has_null_bitmap() && index->get_doc_count() != row_count_) {
      status = Status::InternalError(
          "Vector NULL bitmap disagrees with index: ", index_file_path_);
    }
    if (!status.ok()) {
      index->close();
      index.reset();
    }
    return status;
  } else {
    return Status::InvalidArgument("Engine name not supported");
  }
}

Status VectorColumnIndexer::create_proxima_index(
    const vector_column_params::ReadOptions &read_options,
    bool use_empty_flat) {
  FieldSchema storage_field(field_schema_);
  empty_flat_index_ =
      use_empty_flat && has_null_bitmap() && can_use_empty_flat();
  if (empty_flat_index_) {
    auto params = std::dynamic_pointer_cast<VectorIndexParams>(
        field_schema_.index_params());
    storage_field.set_index_params(
        std::make_shared<FlatIndexParams>(params->metric_type()));
  }
  auto index_param_result =
      ProximaEngineHelper::convert_to_engine_index_param(storage_field);
  if (!index_param_result.has_value()) {
    return Status::InvalidArgument(index_param_result.error().message());
  }
  auto &index_param = index_param_result.value();

  index = core_interface::IndexFactory::CreateAndInitIndex(*index_param);
  if (index == nullptr) {
    return Status::InternalError("Failed to create index");
  }

  auto storage_type =
      read_options.use_mmap
          ? core_interface::StorageOptions::StorageType::kMMAP
          : core_interface::StorageOptions::StorageType::kBufferPool;

  if (0 != index->open(this->index_file_path(),
                       {storage_type, read_options.create_new,
                        read_options.read_only})) {
    return Status::InternalError("Failed to open index");
  }

  return Status::OK();
}

Status VectorColumnIndexer::flush() {
  std::unique_lock lock(nulls_mutex_);
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }
  auto status = ensure_empty_index();
  if (!status.ok()) return status;

  if (0 != index->flush()) {
    return Status::InternalError("Failed to flush index");
  }
  return flush_nulls();
}


Status VectorColumnIndexer::close() {
  std::unique_lock search_lock(search_mutex_);
  std::unique_lock lock(nulls_mutex_);
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  auto status = ensure_empty_index();
  if (!status.ok()) return status;
  status = flush_nulls();
  if (!status.ok()) return status;
  if (0 != index->close()) {
    return Status::InternalError("Failed to close index");
  }
  index.reset();
  return Status::OK();
}

Status VectorColumnIndexer::ensure_empty_index() {
  if (has_null_bitmap() && can_use_empty_flat() && !read_only_ &&
      !empty_flat_index_) {
    return recreate_empty_index(true);
  }
  return Status::OK();
}

Status VectorColumnIndexer::recreate_empty_index(bool use_empty_flat) {
  if (index->close() != 0)
    return Status::InternalError("Failed to close empty index");
  index.reset();
  if (FileHelper::FileExists(index_file_path_) &&
      !FileHelper::RemoveFile(index_file_path_))
    return Status::InternalError("Failed to replace empty vector index");
  auto status = create_proxima_index({use_mmap_, true}, use_empty_flat);
  if (!status.ok()) return status;
  if (row_count_ &&
      index->add({core_interface::NullVector{}}, row_count_ - 1) != 0)
    return Status::InternalError(
        "Failed to restore empty vector document range");
  return Status::OK();
}

Status VectorColumnIndexer::destroy() {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (close() != Status::OK()) {
    return Status::InternalError("Failed to close index");
  }
  if (!ailego::File::RemovePath(index_file_path_)) {
    return Status::InternalError("Failed to remove index file");
  }
  if (ailego::File::IsExist(index_file_path_ + ".nulls")) {
    ailego::File::Delete(index_file_path_ + ".nulls");
  }
  return Status::OK();
}

Status VectorColumnIndexer::merge(
    const std::vector<VectorColumnIndexer::Ptr> &indexers,
    const IndexFilter::Ptr &filter,
    const vector_column_params::MergeOptions &merge_options) {
  std::unique_lock search_lock(search_mutex_);
  std::unique_lock lock(nulls_mutex_);
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (indexers.empty()) {
    return Status::OK();
  }
  if (read_only_) return Status::InvalidArgument("Index is not writable");
  if (auto status = pad_legacy_target(); !status.ok()) return status;

  auto engine_filter =
      ProximaEngineHelper::convert_to_engine_filter(filter.get());
  core_interface::MergeOptions engine_options{merge_options.write_concurrency,
                                              merge_options.pool};
  roaring::Roaring merged_nulls = null_rows_;
  uint32_t merged_rows = row_count_;
  if (has_null_bitmap()) {
    uint64_t source_offset = 0;
    size_t added_vectors = 0;
    // Evaluate the document filter once. Core consumes this stable snapshot
    // when assigning IDs over the complete ranges, including NULL tails.
    auto dropped = std::make_shared<roaring::Roaring64Map>();
    for (const auto &source : indexers) {
      if (source->index_file_path() == index_file_path()) continue;
      const uint32_t rows = source->row_count();
      for (uint32_t row = 0; row < rows; ++row) {
        if (filter && filter->is_filtered(source_offset + row)) {
          dropped->add(source_offset + row);
          continue;
        }
        if (merged_rows == UINT32_MAX)
          return Status::InvalidArgument("Too many vector rows to merge");
        if (source->has_vector(row))
          ++added_vectors;
        else
          merged_nulls.add(merged_rows);
        ++merged_rows;
      }
      source_offset += rows;
    }
    if (filter) {
      engine_filter->set(
          [dropped](uint64_t row) { return dropped->contains(row); });
    }
    if (added_vectors == 0) {
      if (merged_rows > row_count_) {
        if (can_use_empty_flat() && !empty_flat_index_) {
          auto status = recreate_empty_index(true);
          if (!status.ok()) return status;
        }
        if (index->add({core_interface::NullVector{}}, merged_rows - 1) != 0)
          return Status::InternalError(
              "Failed to append NULL vector documents");
      }
      if (index->get_doc_count() != merged_rows)
        return Status::InternalError("NULL vector merge lost document slots");
      null_rows_ = std::move(merged_nulls);
      row_count_ = merged_rows;
      legacy_without_validity_ = false;
      nulls_dirty_ = true;
      return Status::OK();
    }
    if (empty_flat_index_) {
      auto status = recreate_empty_index(false);
      if (!status.ok()) return status;
    }
  }
  // Old indexes omitted trailing NULLs. Keep the encoded source untouched
  // and insert its missing rows before the next source's first document.
  std::vector<std::unique_ptr<ailego::StagedPath>> padding_files;
  std::vector<core_interface::Index::Pointer> engine_indexers;
  for (const auto &source : indexers) {
    if (source->index_file_path() == index_file_path()) continue;
    engine_indexers.push_back(source->index);
    if (!source->legacy_without_validity_) continue;
    const auto physical_rows = source->index->get_doc_count();
    if (physical_rows == source->row_count()) continue;

    auto path = std::make_unique<ailego::StagedPath>();
    if (!path->prepare(index_file_path_))
      return Status::InternalError("Cannot prepare legacy vector padding");
    FieldSchema flat(source->field_schema_);
    flat.set_nullable(false);
    // Keep the stored precision: sparse FP16 sources in particular cannot
    // merge with a Flat padding source declared as unencoded FP32.
    if (flat.index_type() != IndexType::FLAT) {
      auto params =
          std::static_pointer_cast<VectorIndexParams>(flat.index_params());
      flat.set_index_params(MakeDefaultQuantVectorIndexParams(
          params->metric_type(), params->quantize_type(),
          params->quantizer_param()));
    }
    VectorColumnIndexer padding(path->path(), flat);
    auto status = padding.open({true, true});
    if (!status.ok()) return status;
    const uint32_t missing = source->row_count() - physical_rows;
    if (padding.index->add({core_interface::NullVector{}}, missing - 1) != 0)
      return Status::InternalError("Cannot allocate legacy vector padding");
    padding_files.push_back(std::move(path));
    engine_indexers.push_back(std::move(padding.index));
  }
  if (index->merge(engine_indexers, *engine_filter, engine_options) != 0)
    return Status::InternalError("Failed to merge index");
  if (has_null_bitmap()) {
    if (index->get_doc_count() != merged_rows)
      return Status::InternalError("Vector merge lost document slots");
    null_rows_ = std::move(merged_nulls);
    row_count_ = merged_rows;
    legacy_without_validity_ = false;
    nulls_dirty_ = true;
  }
  return Status::OK();
}

Status VectorColumnIndexer::insert(
    const vector_column_params::VectorData &vector_data, uint32_t doc_id) {
  std::unique_lock lock(nulls_mutex_);
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (has_null_bitmap() && doc_id == UINT32_MAX)
    return Status::InvalidArgument("Vector row ID is out of range");
  if (read_only_) return Status::InvalidArgument("Index is not writable");
  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (!engine_vector_data) return engine_vector_data.error();
  if (auto status = pad_legacy_target(); !status.ok()) return status;
  if (empty_flat_index_) {
    auto status = recreate_empty_index(false);
    if (!status.ok()) return status;
  }
  if (has_null_bitmap() && doc_id > row_count_ &&
      index->add({core_interface::NullVector{}}, doc_id - 1) != 0)
    return Status::InternalError("Failed to allocate skipped vector documents");
  if (index->add(engine_vector_data.value(), doc_id) != 0)
    return Status::InternalError("Failed to add vector to index");
  if (has_null_bitmap()) {
    // Direct callers can skip IDs; those gaps have the same NULL semantics
    // as the invalid-key slots created by Flat and the graph streamers.
    if (doc_id > row_count_) null_rows_.addRange(row_count_, doc_id);
    null_rows_.remove(doc_id);
    row_count_ = std::max(row_count_, doc_id + 1);
    legacy_without_validity_ = false;
    nulls_dirty_ = true;
  }
  return Status::OK();
}

Result<vector_column_params::VectorDataBuffer> VectorColumnIndexer::fetch(
    uint32_t doc_id) const {
  std::shared_lock lock(nulls_mutex_);
  if (index == nullptr) {
    return tl::make_unexpected(Status::InvalidArgument("Index not opened"));
  }
  if (has_null_bitmap()) {
    if (doc_id >= row_count_)
      return tl::make_unexpected(
          Status::InternalError("Vector row outside block"));
    if (!has_vector(doc_id))
      return tl::make_unexpected(Status::NotFound("NULL vector"));
  }

  auto vector_data_buffer = core_interface::VectorDataBuffer();

  if (0 != index->fetch(doc_id, &vector_data_buffer)) {
    return tl::make_unexpected(
        Status::InternalError("Failed to fetch vector from index"));
  }
  return ProximaEngineHelper::move_from_engine_vector_buffer(
             std::move(vector_data_buffer), is_sparse_)
      .value();
}

Result<VectorColumnIndexer::SearchIndexes>
VectorColumnIndexer::acquire_search_indexes(
    const VectorColumnIndexer *reference,
    std::vector<uint64_t> *candidates) const {
  SearchIndexes result;
  result.primary_lock = std::shared_lock(search_mutex_, std::defer_lock);
  if (reference && reference != this) {
    result.reference_lock =
        std::shared_lock(reference->search_mutex_, std::defer_lock);
    std::lock(result.primary_lock, result.reference_lock);
  } else {
    result.primary_lock.lock();
  }
  auto snapshot = [](const VectorColumnIndexer &column,
                     core_interface::Index::Pointer &backing,
                     std::vector<uint64_t> *keys) -> Status {
    std::shared_lock lock(column.nulls_mutex_);
    if (!column.index) return Status::InvalidArgument("Index not opened");
    if (column.has_null_bitmap()) {
      // Appends may replace an all-NULL backing. Only nonempty backings
      // escape this lock and those remain in place until merge or close.
      if (column.all_null()) return Status::OK();
      if (keys) {
        auto is_missing = [&](uint64_t row) {
          return row > UINT32_MAX || !column.has_vector(row);
        };
        keys->erase(std::remove_if(keys->begin(), keys->end(), is_missing),
                    keys->end());
        if (keys->empty()) return Status::OK();
      }
    }
    backing = column.index;
    return Status::OK();
  };
  auto status = snapshot(*this, result.primary, candidates);
  if (!status.ok()) return tl::make_unexpected(status);
  if (reference == this) {
    result.reference = result.primary;
  } else if (reference && result.primary) {
    status = snapshot(*reference, result.reference, nullptr);
    if (!status.ok()) return tl::make_unexpected(status);
  }
  return result;
}

Result<IndexResults::Ptr> VectorColumnIndexer::search(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params) {
  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  core_interface::SearchResult search_result;
  auto engine_query_param_result =
      ProximaEngineHelper::convert_to_engine_query_param(field_schema_,
                                                         query_params);
  if (!engine_query_param_result.has_value()) {
    return tl::make_unexpected(engine_query_param_result.error());
  }
  auto &engine_query_param = engine_query_param_result.value();
  if (query_params.bf_pks.size() > 1) {
    LOG_ERROR("bf_pks size > 1 is not supported");
    return tl::make_unexpected(
        Status::InvalidArgument("bf_pks size > 1 is not supported"));
  } else if (query_params.bf_pks.size() == 1) {
    engine_query_param->bf_pks =
        std::make_shared<std::vector<uint64_t>>(query_params.bf_pks.front());
  }
  const auto &refiner = query_params.refiner_param;
  auto indexes = acquire_search_indexes(
      refiner ? refiner->reference_indexer.get() : nullptr,
      engine_query_param->bf_pks.get());
  if (!indexes) return tl::make_unexpected(indexes.error());
  if (!indexes->primary) {
    IndexResults::Ptr empty = std::make_shared<VectorIndexResults>(
        is_sparse_, core::IndexDocumentList{}, std::vector<std::string>{},
        std::vector<std::string>{});
    return empty;
  }
  if (refiner) {
    engine_query_param->refiner_param =
        std::make_shared<core_interface::RefinerParam>(
            core_interface::RefinerParam{refiner->scale_factor_,
                                         indexes->reference});
  }
  if (0 != indexes->primary->search(engine_vector_data.value(),
                                    std::move(engine_query_param),
                                    &search_result)) {
    return tl::make_unexpected(
        Status::InternalError("Failed to search vector"));
  }

  // Return grouped results when group_by is active
  if (!search_result.group_doc_list_.empty()) {
    auto result = std::make_shared<GroupVectorIndexResults>(
        std::move(search_result.group_doc_list_),
        std::move(search_result.group_reverted_vector_list_),
        std::move(search_result.group_reverted_sparse_values_list_));
    return result;
  }

  auto result = std::make_shared<VectorIndexResults>(
      is_sparse_, std::move(search_result.doc_list_),
      std::move(search_result.reverted_vector_list_),
      std::move(search_result.reverted_sparse_values_list_));
  return result;
}

Status VectorColumnIndexer::search_internal_ids(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params, int64_t *output_ids,
    float *output_scores, const VectorColumnIndexer *reference_indexer) {
  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (!engine_vector_data) return engine_vector_data.error();
  return ProximaEngineHelper::search_internal_ids(
      *this, engine_vector_data.value(), query_params.query_params,
      query_params.topk, query_params.filter, reference_indexer, output_ids,
      output_scores);
}

}  // namespace zvec
