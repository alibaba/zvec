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
#include <limits>
#include <memory>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_param_builders.h>
#include <zvec/db/doc.h>
#include <zvec/db/query_params.h>
#include <zvec/db/status.h>
#include "db/index/common/hnsw_rabitq_params_internal.h"
#include "zvec/db/index_params.h"
#include "zvec/db/type.h"
#include "vector_column_indexer.h"
#include "vector_column_params.h"


namespace zvec {
// TODO: rename file extension
class ProximaEngineHelper {
  // Cosine Flat stores FP32 coordinates followed by a norm. Cosine training
  // and graph distances are invariant to that norm, so expose only the
  // coordinates without copying the dataset. Keep iteration and block access
  // delegated to the source to preserve its stride, errors and pin lifetimes.
  class CosineCoordinateProvider final : public core::IndexProvider {
   public:
    explicit CosineCoordinateProvider(core::IndexProvider::Pointer source)
        : source_(std::move(source)) {}

    size_t count() const override {
      return source_->count();
    }
    size_t dimension() const override {
      return source_->dimension();
    }
    core::IndexMeta::DataType data_type() const override {
      return source_->data_type();
    }
    size_t element_size() const override {
      return dimension() * sizeof(float);
    }
    bool multipass() const override {
      return source_->multipass();
    }
    Iterator::Pointer create_iterator() override {
      return source_->create_iterator();
    }
    const void *get_vector(uint64_t key) const override {
      return source_->get_vector(key);
    }
    int get_vector(uint64_t key,
                   core::IndexStorage::MemoryBlock &block) const override {
      return source_->get_vector(key, block);
    }
    int get_vectors(
        const uint64_t *keys, uint32_t count,
        std::vector<core::IndexStorage::MemoryBlock> &blocks) const override {
      return source_->get_vectors(keys, count, blocks);
    }
    const std::string &owner_class() const override {
      return source_->owner_class();
    }

   private:
    core::IndexProvider::Pointer source_;
  };

 public:
  static Result<vector_column_params::VectorDataBuffer>
  move_from_engine_vector_buffer(
      const core_interface::VectorDataBuffer &&vector_data_buffer,
      bool is_sparse) {
    if (is_sparse) {
      auto sparse_vector_buffer = std::get<core_interface::SparseVectorBuffer>(
          vector_data_buffer.vector_buffer);
      return vector_column_params::VectorDataBuffer{
          vector_column_params::SparseVectorBuffer{
              std::move(sparse_vector_buffer.indices),
              std::move(sparse_vector_buffer.values)}};
    }
    auto dense_vector_buffer = std::get<core_interface::DenseVectorBuffer>(
        vector_data_buffer.vector_buffer);
    return vector_column_params::VectorDataBuffer{
        vector_column_params::DenseVectorBuffer{
            std::move(dense_vector_buffer.data)}};
  }

  static Result<vector_column_params::VectorData> convert_from_engine_vector(
      const core_interface::VectorData &vector_data, bool is_sparse) {
    if (is_sparse) {
      auto engine_vector =
          std::get<core_interface::SparseVector>(vector_data.vector);
      return vector_column_params::VectorData{
          vector_column_params::SparseVector{engine_vector.count,
                                             engine_vector.indices,
                                             engine_vector.values}};
    }
    auto engine_vector =
        std::get<core_interface::DenseVector>(vector_data.vector);
    return vector_column_params::VectorData{
        vector_column_params::DenseVector{engine_vector.data}};
  }

  // convert to engine vector
  static Result<core_interface::VectorData> convert_to_engine_vector(
      const vector_column_params::VectorData &vector_data, bool is_sparse) {
    if (is_sparse) {
      auto db_vector =
          std::get<vector_column_params::SparseVector>(vector_data.vector);
      auto engine_vector = core_interface::SparseVector{
          db_vector.count, const_cast<void *>(db_vector.indices),
          const_cast<void *>(db_vector.values)};
      return core_interface::VectorData{engine_vector};
    }

    auto db_vector =
        std::get<vector_column_params::DenseVector>(vector_data.vector);
    auto engine_vector =
        core_interface::DenseVector{const_cast<void *>(db_vector.data)};
    return core_interface::VectorData{engine_vector};
  }

  // convert_filter
  static std::shared_ptr<core_interface::IndexFilter> convert_to_engine_filter(
      const IndexFilter *filter) {
    auto engine_filter = std::make_shared<core_interface::IndexFilter>();
    if (filter != nullptr) {
      engine_filter->set(
          [filter](uint64_t id) { return filter->is_filtered(id); });
    }
    return engine_filter;
  }

  // Synchronous search with call-local parameters, shared by the direct
  // read-only collection route and the general column-indexer route.
  static Status search_internal_ids(
      const VectorColumnIndexer &indexer,
      const core_interface::VectorData &vector_data,
      const QueryParams::Ptr &query_params, uint32_t topk,
      const IndexFilter *filter, const VectorColumnIndexer *reference_indexer,
      int64_t *output_ids, float *output_scores,
      bool preserve_refine_order = false) {
    auto *index = indexer.index.get();
    if (!index) return Status::InvalidArgument("Index not opened");
    auto search = [&](auto engine_query_param) -> Status {
      engine_query_param.topk = topk;
      if (query_params) {
        auto status = ProximaEngineHelper::update_engine_query_param(
            query_params->type(), query_params, &engine_query_param, nullptr);
        if (!status.ok()) return status;
      }
      if (filter) {
        engine_query_param.filter =
            ProximaEngineHelper::convert_to_engine_filter(filter);
      }
      core_interface::RefinerParam refiner;
      if (reference_indexer) {
        refiner.scale_factor_ = query_params->scale_factor();
        refiner.reference_index = core_interface::Index::Pointer(
            core_interface::Index::Pointer{}, reference_indexer->index.get());
        engine_query_param.refiner_param =
            std::shared_ptr<core_interface::RefinerParam>(
                std::shared_ptr<core_interface::RefinerParam>{}, &refiner);
      }
      // search_internal_ids and its fallback are synchronous. Borrow call-local
      // parameters without a control block; no mutable state is shared between
      // queries, and both indexers remain owned by the caller throughout
      // search.
      const core_interface::BaseIndexQueryParam::Pointer params(
          core_interface::BaseIndexQueryParam::Pointer{}, &engine_query_param);
      if (reference_indexer && preserve_refine_order) {
        // Public Query must retain the general refiner's selection at tied
        // cutoffs. Sorting the compact results cannot recover an omitted ID.
        core_interface::SearchResult result;
        if (index->search(vector_data, params, &result) != 0) {
          return Status::InternalError("Failed to search vector");
        }
        const size_t count = std::min<size_t>(topk, result.doc_list_.size());
        for (size_t i = 0; i < count; ++i) {
          output_ids[i] = static_cast<int64_t>(result.doc_list_[i].key());
          if (output_scores) output_scores[i] = result.doc_list_[i].score();
        }
        std::fill(output_ids + count, output_ids + topk, int64_t{-1});
        if (output_scores) {
          std::fill(output_scores + count, output_scores + topk,
                    std::numeric_limits<float>::quiet_NaN());
        }
      } else if (index->search_internal_ids(vector_data, params, output_ids,
                                            output_scores) != 0) {
        return Status::InternalError("Failed to search vector");
      }
      return Status::OK();
    };
    switch (indexer.field_schema_.index_type()) {
      case IndexType::FLAT:
        return search(core_interface::FlatQueryParam{});
      case IndexType::HNSW:
        return search(core_interface::HNSWQueryParam{});
      case IndexType::HNSW_RABITQ:
        return search(core_interface::HNSWRabitqQueryParam{});
      case IndexType::IVF:
        return search(core_interface::IVFQueryParam{});
      case IndexType::IVF_RABITQ:
        return search(core_interface::IVFRabitqQueryParam{});
      case IndexType::DISKANN:
        return search(core_interface::DiskAnnQueryParam{});
      case IndexType::VAMANA:
        return search(core_interface::VamanaQueryParam{});
      default:
        return Status::InvalidArgument("unsupported index type");
    }
  }

 private:
  template <typename DbParam, typename EngineParam, typename Update>
  static bool _update_query_param(
      const QueryParams::Ptr &params,
      core_interface::BaseIndexQueryParam *engine,
      const core_interface::BaseIndexQueryParam *defaults, Update update) {
    const auto *p = dynamic_cast<const DbParam *>(params.get());
    if (params && !p) {
      // Flat fallback consumes only common fields, so base QueryParams is
      // sufficient even when it carries the original graph index type.
      return dynamic_cast<core_interface::FlatQueryParam *>(engine) != nullptr;
    }
    if (auto *e = dynamic_cast<EngineParam *>(engine)) {
      update(p, e, static_cast<const EngineParam *>(defaults));
    }
    return true;
  }

  template <typename EngineQueryParamType>
  static Result<std::shared_ptr<EngineQueryParamType>>
  _build_common_query_param(
      const vector_column_params::QueryParams &db_query_params) {
    auto engine_query_param = std::make_shared<EngineQueryParamType>();
    engine_query_param->topk = db_query_params.topk;
    engine_query_param->fetch_vector = db_query_params.fetch_vector;

    if (db_query_params.filter) {
      engine_query_param->filter =
          convert_to_engine_filter(db_query_params.filter);
    }

    if (db_query_params.query_params) {
      auto status = update_engine_query_param(
          db_query_params.query_params->type(), db_query_params.query_params,
          engine_query_param.get(), nullptr);
      if (!status.ok()) return tl::make_unexpected(status);
    }
    if (db_query_params.refiner_param) {
      {
        core_interface::RefinerParam rp;
        rp.scale_factor_ = db_query_params.refiner_param->scale_factor_;
        rp.reference_index =
            db_query_params.refiner_param->reference_indexer->index;
        engine_query_param->refiner_param =
            std::make_shared<core_interface::RefinerParam>(rp);
      }
    }
    if (db_query_params.group_by) {
      engine_query_param->group_by_param =
          std::make_shared<core_interface::GroupByParam>();
      engine_query_param->group_by_param->group_topk =
          db_query_params.group_by->group_topk;
      engine_query_param->group_by_param->group_count =
          db_query_params.group_by->group_count;
      engine_query_param->group_by_param->group_by =
          db_query_params.group_by->group_by;
    }

    return engine_query_param;
  }

 public:
  // Update an existing engine parameter object without allocating. The DB
  // type can differ from the engine type while an untrained graph uses Flat.
  // A null engine validates only; defaults restores values when params is null.
  static Status update_engine_query_param(
      IndexType index_type, const zvec::QueryParams::Ptr &params,
      core_interface::BaseIndexQueryParam *engine,
      const core_interface::BaseIndexQueryParam *defaults) {
    if (params && params->type() != index_type) {
      return Status::InvalidArgument(
          "query parameter type does not match the field index");
    }
    bool valid = false;
    switch (index_type) {
      case IndexType::VAMANA:
        valid = _update_query_param<VamanaQueryParams,
                                    core_interface::VamanaQueryParam>(
            params, engine, defaults,
            [](const auto *p, auto *e, const auto *d) {
              e->ef_search = p ? p->ef_search() : d->ef_search;
              e->prefetch_offset =
                  p ? p->prefetch_offset() : d->prefetch_offset;
              e->prefetch_lines = p ? p->prefetch_lines() : d->prefetch_lines;
            });
        break;
      case IndexType::HNSW:
        valid = _update_query_param<HnswQueryParams,
                                    core_interface::HNSWQueryParam>(
            params, engine, defaults,
            [](const auto *p, auto *e, const auto *d) {
              e->ef_search = p ? p->ef() : d->ef_search;
              e->prefetch_offset =
                  p ? p->prefetch_offset() : d->prefetch_offset;
              e->prefetch_lines = p ? p->prefetch_lines() : d->prefetch_lines;
            });
        break;
      case IndexType::HNSW_RABITQ:
        valid = _update_query_param<HnswRabitqQueryParams,
                                    core_interface::HNSWRabitqQueryParam>(
            params, engine, defaults,
            [](const auto *p, auto *e, const auto *d) {
              e->ef_search = p ? p->ef() : d->ef_search;
            });
        break;
      case IndexType::IVF:
        valid =
            _update_query_param<IVFQueryParams, core_interface::IVFQueryParam>(
                params, engine, defaults,
                [](const auto *p, auto *e, const auto *d) {
                  e->nprobe = p ? p->nprobe() : d->nprobe;
                });
        break;
      case IndexType::IVF_RABITQ: {
        // An untrained IVF_RABITQ field can be backed by Flat.  In that case
        // only the common query fields are consumed, and a base QueryParams is
        // sufficient.  The collection/query validation path has already
        // checked the logical field's concrete parameters.
        if (dynamic_cast<core_interface::FlatQueryParam *>(engine) == nullptr &&
            params) {
          const auto *ivf =
              dynamic_cast<const IvfRabitqQueryParams *>(params.get());
          if (!ivf) {
            return Status::InvalidArgument(
                "Invalid query: IVF_RABITQ index requires "
                "IvfRabitqQueryParams");
          }
          if (ivf->nprobe() <= 0) {
            return Status::InvalidArgument(
                "Invalid query: IVF_RABITQ nprobe must be greater than 0");
          }
        }
        valid = _update_query_param<IvfRabitqQueryParams,
                                    core_interface::IVFRabitqQueryParam>(
            params, engine, defaults,
            [](const auto *p, auto *e, const auto *d) {
              e->nprobe = p ? p->nprobe() : d->nprobe;
            });
        break;
      }
      case IndexType::DISKANN:
        valid = _update_query_param<DiskAnnQueryParams,
                                    core_interface::DiskAnnQueryParam>(
            params, engine, defaults,
            [](const auto *p, auto *e, const auto *d) {
              e->list_size = p ? p->list_size() : d->list_size;
            });
        break;
      case IndexType::FLAT:
        // Flat has no index-specific fields; base QueryParams is sufficient.
        valid = true;
        break;
      default:
        break;
    }
    if (!valid)
      return Status::InvalidArgument("unsupported query parameter type");
    if (engine) {
      engine->radius = params ? params->radius() : defaults->radius;
      engine->is_linear = params ? params->is_linear() : defaults->is_linear;
    }
    return Status::OK();
  }

  static Result<core_interface::BaseIndexQueryParam::Pointer>
  convert_to_engine_query_param(
      const FieldSchema &field_schema,
      const vector_column_params::QueryParams &query_params) {
    if (!field_schema.index_params()) {
      return tl::make_unexpected(Status::InvalidArgument("nullptr"));
    }
    switch (field_schema.index_params()->type()) {
      case IndexType::FLAT: {
        // auto db_index_params =
        //     dynamic_cast<const FlatIndexParams
        //     *>(field_schema.index_params());
        auto flat_query_param_result =
            _build_common_query_param<core_interface::FlatQueryParam>(
                query_params);
        if (!flat_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              flat_query_param_result.error().message()));
        }
        return std::move(flat_query_param_result.value());
      }

      case IndexType::HNSW: {
        auto hnsw_query_param_result =
            _build_common_query_param<core_interface::HNSWQueryParam>(
                query_params);
        if (!hnsw_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              hnsw_query_param_result.error().message()));
        }
        auto &hnsw_query_param = hnsw_query_param_result.value();
        return std::move(hnsw_query_param);
      }

      case IndexType::HNSW_RABITQ: {
        auto hnsw_query_param_result =
            _build_common_query_param<core_interface::HNSWRabitqQueryParam>(
                query_params);
        if (!hnsw_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              hnsw_query_param_result.error().message()));
        }
        auto &hnsw_query_param = hnsw_query_param_result.value();
        return std::move(hnsw_query_param);
      }

      case IndexType::IVF: {
        auto ivf_query_param_result =
            _build_common_query_param<core_interface::IVFQueryParam>(
                query_params);
        if (!ivf_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              ivf_query_param_result.error().message()));
        }
        auto &ivf_query_param = ivf_query_param_result.value();
        return std::move(ivf_query_param);
      }

      case IndexType::IVF_RABITQ: {
        auto ivf_rabitq_query_param_result =
            _build_common_query_param<core_interface::IVFRabitqQueryParam>(
                query_params);
        if (!ivf_rabitq_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              ivf_rabitq_query_param_result.error().message()));
        }
        auto &ivf_rabitq_query_param = ivf_rabitq_query_param_result.value();
        return std::move(ivf_rabitq_query_param);
      }

      case IndexType::DISKANN: {
        auto diskann_query_param_result =
            _build_common_query_param<core_interface::DiskAnnQueryParam>(
                query_params);
        if (!diskann_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              diskann_query_param_result.error().message()));
        }
        auto &diskann_query_param = diskann_query_param_result.value();
        return std::move(diskann_query_param);
      }

      case IndexType::VAMANA: {
        auto vamana_query_param_result =
            _build_common_query_param<core_interface::VamanaQueryParam>(
                query_params);
        if (!vamana_query_param_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build query param: " +
              vamana_query_param_result.error().message()));
        }
        auto &vamana_query_param = vamana_query_param_result.value();
        return std::move(vamana_query_param);
      }

      default:
        return tl::make_unexpected(Status::InvalidArgument("not supported"));
    }
  }

  static Result<core_interface::MetricType> convert_to_engine_metric_type(
      MetricType metric_type) {
    switch (metric_type) {
      case MetricType::MIPSL2:
        return core_interface::MetricType::kMIPSL2sq;
      case MetricType::IP:
        return core_interface::MetricType::kInnerProduct;
      case MetricType::L2:
        return core_interface::MetricType::kL2sq;
      case MetricType::COSINE:
        return core_interface::MetricType::kCosine;
      default:
        return tl::make_unexpected(
            Status::InvalidArgument("unsupported metric type"));
    }
  }

  static Result<core_interface::QuantizerType> convert_to_engine_quantize_type(
      QuantizeType quantize_type) {
    switch (quantize_type) {
      case QuantizeType::UNDEFINED:
        return core_interface::QuantizerType::kNone;
      case QuantizeType::FP16:
        return core_interface::QuantizerType::kFP16;
      case QuantizeType::INT8:
        return core_interface::QuantizerType::kInt8;
      case QuantizeType::PQ:
        return core_interface::QuantizerType::kPQ;
      case QuantizeType::INT4:
        return core_interface::QuantizerType::kInt4;
      case QuantizeType::RABITQ:
        return core_interface::QuantizerType::kRabitq;
      case QuantizeType::UNIFORM_UINT7:
        return core_interface::QuantizerType::kUniformUint7;
      case QuantizeType::UNIFORM_UINT8:
        return core_interface::QuantizerType::kUniformUint8;
      case QuantizeType::UNIFORM_UINT4:
        return core_interface::QuantizerType::kUniformUint4;
      default:
        return tl::make_unexpected(
            Status::InvalidArgument("unsupported quantize type"));
    }
  }

  static Result<core_interface::DataType> convert_to_engine_data_type(
      DataType data_type) {
    switch (data_type) {
      case DataType::VECTOR_FP32:
      case DataType::SPARSE_VECTOR_FP32:
        return core_interface::DataType::DT_FP32;

      case DataType::VECTOR_FP16:
      case DataType::SPARSE_VECTOR_FP16:
        return core_interface::DataType::DT_FP16;

      case DataType::VECTOR_INT8:
        return core_interface::DataType::DT_INT8;

      case DataType::VECTOR_UINT8:
        return core_interface::DataType::DT_UINT8;

      default:
        return tl::make_unexpected(
            Status::InvalidArgument("unsupported data type"));
    }
  }

 private:
  template <typename DBIndexParamType, typename IndexParamBuilderType>
  static Result<std::shared_ptr<IndexParamBuilderType>>
  _build_common_index_param(const FieldSchema &field_schema) {
    auto db_index_params = dynamic_cast<const DBIndexParamType *>(
        field_schema.index_params().get());
    if (db_index_params == nullptr) {
      return tl::make_unexpected(Status::InvalidArgument("bad_cast"));
    }
    auto index_param_builder = std::make_shared<IndexParamBuilderType>();

    // db will ensure the id is consecutive
    index_param_builder->with_use_id_map(false);

    index_param_builder->with_is_sparse(field_schema.is_sparse_vector())
        .with_dimension(field_schema.dimension());
    if (auto data_type_result =
            convert_to_engine_data_type(field_schema.data_type());
        data_type_result.has_value()) {
      index_param_builder->with_data_type(data_type_result.value());
    } else {
      return tl::make_unexpected(
          Status::InvalidArgument("unsupported data type"));
    }
    if (auto metric_type_result =
            convert_to_engine_metric_type(db_index_params->metric_type());
        metric_type_result.has_value()) {
      index_param_builder->with_metric_type(metric_type_result.value());
    } else {
      return tl::make_unexpected(
          Status::InvalidArgument("unsupported metric type"));
    }
    if (auto quantize_type =
            convert_to_engine_quantize_type(db_index_params->quantize_type());
        quantize_type.has_value()) {
      auto quantizer =
          core_interface::QuantizerParam::Create(quantize_type.value());
      if (auto rabitq =
              std::dynamic_pointer_cast<core_interface::RabitqQuantizerParam>(
                  quantizer)) {
        const auto &settings = db_index_params->quantizer_param();
        rabitq->total_bits = settings.total_bits();
        rabitq->num_clusters = settings.num_clusters();
        rabitq->sample_count = settings.sample_count();
        rabitq->niters = settings.n_iters();
      } else if (quantize_type.value() == core_interface::QuantizerType::kPQ) {
        auto pq = std::static_pointer_cast<core_interface::PqQuantizerParam>(
            quantizer);
        const auto &params = db_index_params->quantizer_param();
        pq->num_chunk = params.num_chunk();
        pq->num_bits = params.num_bits();
        pq->fast_scan = params.fast_scan();
        pq->opq_iter = params.opq_iter();
        pq->opq_pq_iter = params.opq_pq_iter();
      }
      index_param_builder->with_quantizer_param(quantizer);
    } else {
      return tl::make_unexpected(
          Status::InvalidArgument("unsupported quantize type"));
    }
    index_param_builder->with_enable_rotate(db_index_params->enable_rotate());
    return index_param_builder;
  }

 public:
  static Result<core_interface::BaseIndexParam::Pointer>
  convert_to_engine_index_param(const FieldSchema &field_schema) {
    if (!field_schema.index_params()) {
      return tl::make_unexpected(
          Status::InvalidArgument("field_schema.index_params nullptr"));
    }

    switch (field_schema.index_params()->type()) {
      case IndexType::FLAT: {
        auto index_param_builder =
            _build_common_index_param<FlatIndexParams,
                                      core_interface::FlatIndexParamBuilder>(
                field_schema);
        if (!index_param_builder.has_value()) {
          return tl::make_unexpected(
              Status::InvalidArgument("failed to build index param: " +
                                      index_param_builder.error().message()));
        }
        auto db_index_params = dynamic_cast<const FlatIndexParams *>(
            field_schema.index_params().get());
        index_param_builder.value()->with_use_contiguous_memory(
            db_index_params->use_contiguous_memory());
        if (db_index_params->storage_data_type() != DataType::UNDEFINED) {
          auto storage_data_type =
              convert_to_engine_data_type(db_index_params->storage_data_type());
          if (!storage_data_type.has_value()) {
            return tl::make_unexpected(
                Status::InvalidArgument("unsupported Flat storage data type"));
          }
          index_param_builder.value()->with_storage_data_type(
              storage_data_type.value());
        }
        return index_param_builder.value()->build();
      }

      case IndexType::HNSW: {
        auto index_param_builder_result =
            _build_common_index_param<HnswIndexParams,
                                      core_interface::HNSWIndexParamBuilder>(
                field_schema);
        if (!index_param_builder_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build index param: " +
              index_param_builder_result.error().message()));
        }
        auto index_param_builder = index_param_builder_result.value();

        auto db_index_params = dynamic_cast<const HnswIndexParams *>(
            field_schema.index_params().get());
        index_param_builder->with_m(db_index_params->m());
        index_param_builder->with_ef_construction(
            db_index_params->ef_construction());
        index_param_builder->with_use_contiguous_memory(
            db_index_params->use_contiguous_memory());
        if (db_index_params->raw_vector_provider()) {
          auto provider = db_index_params->raw_vector_provider();
          if (db_index_params->quantize_type() == QuantizeType::RABITQ &&
              db_index_params->metric_type() == MetricType::COSINE &&
              provider->data_type() == core::IndexMeta::DT_FP32 &&
              provider->dimension() == field_schema.dimension() &&
              provider->element_size() ==
                  (provider->dimension() + 1) * sizeof(float)) {
            provider = std::make_shared<CosineCoordinateProvider>(provider);
          }
          core::IndexMeta meta(core::IndexMeta::DT_FP32,
                               field_schema.dimension());
          meta.set_metric(
              core_interface::Index::get_metric_name(
                  convert_to_engine_metric_type(db_index_params->metric_type())
                      .value(),
                  false),
              0, ailego::Params{});
          index_param_builder->with_provider(std::move(provider), meta);
        }

        return index_param_builder->build();
      }

      case IndexType::HNSW_RABITQ: {
        auto index_param_builder_result = _build_common_index_param<
            HnswRabitqIndexParams, core_interface::HNSWRabitqIndexParamBuilder>(
            field_schema);
        if (!index_param_builder_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build index param: " +
              index_param_builder_result.error().message()));
        }
        auto index_param_builder = index_param_builder_result.value();

        auto db_index_params = dynamic_cast<const HnswRabitqIndexParams *>(
            field_schema.index_params().get());
        index_param_builder->with_m(db_index_params->m());
        index_param_builder->with_ef_construction(
            db_index_params->ef_construction());
        index_param_builder->with_total_bits(db_index_params->total_bits());
        index_param_builder->with_num_clusters(db_index_params->num_clusters());
        index_param_builder->with_sample_count(db_index_params->sample_count());
        index_param_builder->with_provider(
            detail::HnswRabitqRuntimeAccess::raw_vector_provider(
                *db_index_params));
        index_param_builder->with_reformer(
            detail::HnswRabitqRuntimeAccess::rabitq_reformer(*db_index_params));

        return index_param_builder->build();
      }

      case IndexType::IVF: {
        auto index_param_builder_result = _build_common_index_param<
            IVFIndexParams, core_interface::IVFIndexParamBuilder>(field_schema);
        if (!index_param_builder_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build index param: " +
              index_param_builder_result.error().message()));
        }
        auto index_param_builder = index_param_builder_result.value();

        auto db_index_params = dynamic_cast<const IVFIndexParams *>(
            field_schema.index_params().get());
        index_param_builder->with_n_list(db_index_params->n_list());
        index_param_builder->with_n_iters(db_index_params->n_iters());
        index_param_builder->with_use_soar(db_index_params->use_soar());
        return index_param_builder->build();
      }

      case IndexType::IVF_RABITQ: {
        auto index_param_builder_result = _build_common_index_param<
            IvfRabitqIndexParams, core_interface::IVFRabitqIndexParamBuilder>(
            field_schema);
        if (!index_param_builder_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build index param: " +
              index_param_builder_result.error().message()));
        }
        auto index_param_builder = index_param_builder_result.value();

        auto db_index_params = dynamic_cast<const IvfRabitqIndexParams *>(
            field_schema.index_params().get());
        index_param_builder->with_n_list(db_index_params->nlist());
        index_param_builder->with_total_bits(db_index_params->total_bits());
        index_param_builder->with_sample_count(db_index_params->sample_count());

        return index_param_builder->build();
      }

      case IndexType::DISKANN: {
        auto index_param_builder_result =
            _build_common_index_param<DiskAnnIndexParams,
                                      core_interface::DiskAnnIndexParamBuilder>(
                field_schema);
        if (!index_param_builder_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build index param: " +
              index_param_builder_result.error().message()));
        }
        auto index_param_builder = index_param_builder_result.value();

        auto db_index_params = dynamic_cast<const DiskAnnIndexParams *>(
            field_schema.index_params().get());
        index_param_builder->with_max_degree(db_index_params->max_degree());
        index_param_builder->with_list_size(db_index_params->list_size());
        index_param_builder->with_pq_chunk_num(db_index_params->pq_chunk_num());

        return index_param_builder->build();
      }

      case IndexType::VAMANA: {
        auto index_param_builder_result =
            _build_common_index_param<VamanaIndexParams,
                                      core_interface::VamanaIndexParamBuilder>(
                field_schema);
        if (!index_param_builder_result.has_value()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "failed to build index param: " +
              index_param_builder_result.error().message()));
        }
        auto index_param_builder = index_param_builder_result.value();

        auto db_index_params = dynamic_cast<const VamanaIndexParams *>(
            field_schema.index_params().get());
        index_param_builder->with_max_degree(db_index_params->max_degree());
        index_param_builder->with_search_list_size(
            db_index_params->search_list_size());
        index_param_builder->with_alpha(db_index_params->alpha());
        index_param_builder->with_saturate_graph(
            db_index_params->saturate_graph());
        index_param_builder->with_use_contiguous_memory(
            db_index_params->use_contiguous_memory());
        index_param_builder->with_two_pass_build(
            db_index_params->two_pass_build());
        // db_index_params->use_id_map() is intentionally ignored here:
        // db ensures id is consecutive (see _build_common_index_param), so
        // the engine-level use_id_map is forced to false in the common
        // builder. The flag is preserved on the db-side params for schema
        // round-trip / introspection only.

        return index_param_builder->build();
      }

      default:
        return tl::make_unexpected(Status::InvalidArgument("not supported"));
    }
  }
};
};  // namespace zvec
