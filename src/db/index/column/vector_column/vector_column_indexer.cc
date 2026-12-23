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
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/db/status.h>
#include "engine_helper.hpp"


namespace zvec {

Status VectorColumnIndexer::open(
    const vector_column_params::ReadOptions &read_options) {
  if (index != nullptr) {
    return Status::InvalidArgument("Index already opened");
  }

  // TODO: pass read_options to proxima index
  if (engine_name_ == "proxima") {
    return create_proxima_index(read_options);
  } else {
    return Status::InvalidArgument("Engine name not supported");
  }
}

Status VectorColumnIndexer::create_proxima_index(
    const vector_column_params::ReadOptions &read_options) {
  auto index_param_result =
      ProximaEngineHelper::convert_to_engine_index_param(field_schema_);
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

  read_options_ = read_options;
  return Status::OK();
}

Status VectorColumnIndexer::flush() {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (0 != index->flush()) {
    return Status::InternalError("Failed to flush index");
  }
  return Status::OK();
}


Status VectorColumnIndexer::close() {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (0 != index->close()) {
    return Status::InternalError("Failed to close index");
  }
  index.reset();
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
  return Status::OK();
}

Status VectorColumnIndexer::merge(
    const std::vector<VectorColumnIndexer::Ptr> &indexers,
    const IndexFilter::Ptr &filter,
    const vector_column_params::MergeOptions &merge_options) {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (indexers.empty()) {
    return Status::OK();
  }

  auto engine_indexers = std::vector<core_interface::Index::Pointer>();

  for (auto &indexer : indexers) {
    if (indexer->index_file_path() == this->index_file_path()) {
      continue;
    }
    engine_indexers.push_back(indexer->index);
  }
  auto engine_filter =
      ProximaEngineHelper::convert_to_engine_filter(filter.get());
  if (engine_filter == nullptr) {
    return Status::InvalidArgument("Failed to convert filter");
  }
  const int ret = index->merge(engine_indexers, *engine_filter, merge_options);
  if (merge_options.stop_flag &&
      merge_options.stop_flag->load(std::memory_order_relaxed)) {
    return Status::Cancelled();
  }
  if (ret != 0) {
    return Status::InternalError("Failed to merge index");
  }
  return Status::OK();
}

Status VectorColumnIndexer::insert(
    const vector_column_params::VectorData &vector_data, uint32_t doc_id) {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (0 != index->add(engine_vector_data.value(), doc_id)) {
    return Status::InternalError("Failed to add vector to index");
  }
  return Status::OK();
}

Result<vector_column_params::VectorDataBuffer> VectorColumnIndexer::fetch(
    uint32_t doc_id) const {
  if (index == nullptr) {
    return tl::make_unexpected(Status::InvalidArgument("Index not opened"));
  }

  auto vector_data_buffer = core_interface::VectorDataBuffer();

  const int ret = index->fetch(doc_id, &vector_data_buffer);
  if (ret == core::IndexError_NoMemory) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED, "Vector fetch exceeds budget"));
  }
  if (ret != 0) {
    return tl::make_unexpected(
        Status::InternalError("Failed to fetch vector from index"));
  }
  return ProximaEngineHelper::move_from_engine_vector_buffer(
             std::move(vector_data_buffer), is_sparse_)
      .value();
}

Result<IndexResults::Ptr> VectorColumnIndexer::search(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params) {
  if (index == nullptr) {
    return tl::make_unexpected(Status::InvalidArgument("Index not opened"));
  }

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
  }
  ailego::MemoryReservation batch_memory;
  try {
    auto keys = query_params.candidate_keys;
    if (!keys && !query_params.bf_pks.empty()) {
      const auto &ids = query_params.bf_pks.front();
      keys = std::make_shared<QueryKeys>(ids.size(), budget_query_keys());
      keys->ids.assign(ids.begin(), ids.end());
    }
    if (keys) {
      // Core charges its batch copy only for buffer-backed storage.
      if (keys->budgeted && read_options_.use_mmap) {
        batch_memory.add_array(keys->ids.size(), sizeof(uint64_t));
      }
      engine_query_param->bf_pks =
          std::shared_ptr<std::vector<uint64_t>>(keys, &keys->ids);
    }
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                      "Vector candidate keys exceed budget"));
  }
  const int ret = index->search(engine_vector_data.value(),
                                std::move(engine_query_param), &search_result);
  if (ret == core::IndexError_NoMemory) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED, "Vector search exceeds budget"));
  }
  if (ret != 0) {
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
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }
  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (!engine_vector_data) return engine_vector_data.error();
  return ProximaEngineHelper::search_internal_ids(
      *this, engine_vector_data.value(), query_params.query_params,
      query_params.topk, query_params.filter, reference_indexer, output_ids,
      output_scores);
}

}  // namespace zvec
