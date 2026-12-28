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

#include <memory>
#include <string>
#include <zvec/core/interface/index.h>
#include "algorithm/vamana/vamana_params.h"
#include "algorithm/vamana/vamana_streamer.h"

namespace zvec::core_interface {

int VamanaIndex::merge(const std::vector<Index::Pointer> &indexes,
                       const IndexFilter &filter, const MergeOptions &options) {
  int ret = Index::merge(indexes, filter, options);
  if (ret != 0 || indexes.empty() || !param_.two_pass_build) {
    return ret;
  }

  auto vamana_streamer =
      std::dynamic_pointer_cast<core::VamanaStreamer>(streamer_);
  if (ailego_unlikely(!vamana_streamer)) {
    LOG_ERROR("Failed to access Vamana streamer for two-pass build");
    return core::IndexError_Runtime;
  }
  ret = vamana_streamer->finalize_build(options.stop_flag);
  if (ret != 0) {
    LOG_ERROR("Failed to finalize Vamana two-pass build, err: %s",
              core::IndexError::What(ret));
  }
  return ret;
}

int VamanaIndex::create_and_init_streamer(const BaseIndexParam &param) {
  param_ = dynamic_cast<const VamanaIndexParam &>(param);

  // Validate parameters
  param_.max_degree = std::max(5, std::min(256, param_.max_degree));
  param_.search_list_size =
      std::max(10, std::min(2048, param_.search_list_size));
  if (param_.alpha <= 0.0f) param_.alpha = kDefaultVamanaAlpha;

  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_MAX_DEGREE,
                            static_cast<uint32_t>(param_.max_degree));
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_SEARCH_LIST_SIZE,
                            static_cast<uint32_t>(param_.search_list_size));
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_ALPHA, param_.alpha);
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_MAX_OCCLUSION_SIZE,
                            static_cast<uint32_t>(param_.max_occlusion_size));
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_SATURATE_GRAPH,
                            param_.saturate_graph);
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_GET_VECTOR_ENABLE,
                            true);
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_EF,
                            kDefaultVamanaEfSearch);
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_USE_ID_MAP,
                            param_.use_id_map);
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_USE_CONTIGUOUS_MEMORY,
                            param_.use_contiguous_memory);
  proxima_index_params_.set(core::PARAM_VAMANA_STREAMER_TWO_PASS_BUILD_ENABLE,
                            param_.two_pass_build);

  streamer_ = core::IndexFactory::CreateStreamer("VamanaStreamer");

  if (ailego_unlikely(!streamer_)) {
    LOG_ERROR("Failed to create VamanaStreamer");
    return core::IndexError_Runtime;
  }
  if (ailego_unlikely(
          streamer_->init(proxima_index_meta_, proxima_index_params_) != 0)) {
    LOG_ERROR("Failed to init VamanaStreamer");
    return core::IndexError_Runtime;
  }
  return 0;
}

int VamanaIndex::_validate_search_param(
    const BaseIndexQueryParam::Pointer &search_param) const {
  const auto &vamana_search_param =
      std::dynamic_pointer_cast<VamanaQueryParam>(search_param);
  if (ailego_unlikely(!vamana_search_param)) {
    LOG_ERROR("Invalid search param type, expected VamanaQueryParam");
    return core::IndexError_InvalidArgument;
  }
  if (search_param->group_by_param && search_param->group_by_param->group_by) {
    LOG_ERROR("group_by search is not supported for Vamana index");
    return core::IndexError_Unsupported;
  }
  if (vamana_search_param->ef_search == 0 ||
      vamana_search_param->ef_search > 2048) {
    LOG_ERROR(
        "ef_search must be greater than 0 and less than or equal to 2048.");
    return core::IndexError_Runtime;
  }
  return 0;
}

int VamanaIndex::_prepare_for_search(
    const VectorData & /*vector_data*/,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  if (const int ret = _validate_search_param(search_param); ret != 0) {
    return ret;
  }
  const auto vamana_search_param =
      std::static_pointer_cast<VamanaQueryParam>(search_param);

  context->set_topk(vamana_search_param->topk);
  context->set_fetch_vector(vamana_search_param->fetch_vector);
  if (vamana_search_param->filter && vamana_search_param->filter->is_valid()) {
    context->set_filter(*vamana_search_param->filter);
  } else {
    context->reset_filter();
  }
  if (vamana_search_param->radius > 0.0f) {
    context->set_threshold(vamana_search_param->radius);
  }
  const uint32_t real_search_ef =
      std::max(1u, std::min(2048u, vamana_search_param->ef_search));
  const uint32_t real_search_po =
      std::min(256u, vamana_search_param->prefetch_offset);
  const uint32_t real_search_pl =
      std::min(256u, vamana_search_param->prefetch_lines);
  auto *vamana_context = dynamic_cast<core::VamanaContext *>(context.get());
  if (!vamana_context) return core::IndexError_Cast;
  vamana_context->update_query_params(real_search_ef, real_search_po,
                                      real_search_pl);
  return 0;
}

int VamanaIndex::_get_coarse_search_topk(
    const BaseIndexQueryParam::Pointer &search_param) {
  if (search_param->refiner_param->scale_factor_ != 0) {
    return Index::_get_coarse_search_topk(search_param);
  }

  const auto &vamana_search_param =
      std::dynamic_pointer_cast<VamanaQueryParam>(search_param);
  return std::max(search_param->topk, vamana_search_param->ef_search);
}

}  // namespace zvec::core_interface
