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

#include <sys/stat.h>
#include <signal.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <typeinfo>
#include <ailego/container/bitmap.h>
#include <ailego/parallel/lock.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include "zvec/core/framework/index_error.h"
#include "zvec/core/framework/index_factory.h"
#include "zvec/core/framework/index_plugin.h"
#include "zvec/core/framework/index_storage.h"
#include "zvec/core/interface/index.h"
#include "zvec/core/interface/index_factory.h"
#include "zvec/core/interface/index_param.h"
#include "filter_result_cache.h"
#include "meta_segment_common.h"
#include "txt_input_reader.h"

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include <yaml-cpp/yaml.h>

#ifdef __clang__
#pragma clang diagnostic pop
#elif defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif

using namespace std;
using namespace zvec;
using namespace zvec::core;
using namespace zvec::ailego;


// Optional query grid for the standard recall and bench tools. All cases
// share one opened index and the common external refiner, if configured.
inline bool parse_tool_query_cases(
    const YAML::Node &config,
    const core_interface::BaseIndexQueryParam::Pointer &base,
    std::vector<core_interface::BaseIndexQueryParam::Pointer> &cases) {
  cases.clear();
  const auto grid = config["QueryConfig"]["QueryParams"];
  if (!grid) {
    cases.push_back(base);
    return base != nullptr;
  }
  if (!grid.IsSequence() || grid.size() == 0 || !base) {
    LOG_ERROR("QueryConfig.QueryParams must be a nonempty sequence");
    return false;
  }
  const auto *base_param = base.get();
  for (const auto &entry : grid) {
    if (!entry.IsScalar()) return false;
    auto param = core_interface::IndexFactory::QueryParamDeserializeFromJson<
        core_interface::BaseIndexQueryParam>(entry.as<std::string>());
    const auto *query_param = param.get();
    if (!query_param || typeid(*query_param) != typeid(*base_param))
      return false;
    param->refiner_param = base->refiner_param;
    cases.push_back(std::move(param));
  }
  return true;
}

template <typename T>
bool valid_dense_queries(const std::vector<std::vector<T>> &queries,
                         size_t dimension) {
  return !queries.empty() &&
         (!dimension || std::all_of(queries.begin(), queries.end(),
                                    [dimension](const auto &query) {
                                      return query.size() == dimension;
                                    }));
}

int parse_and_load_index_param(
    YAML::Node &config_node, string &index_dir,
    core_interface::Index::Pointer &index,
    core_interface::BaseIndexQueryParam::Pointer &query_param) {
  // Create Index from config

  if (auto index_config = config_node["IndexCommon"]["IndexConfig"]) {
    std::cout << "IndexConfig: " << index_config.as<string>() << std::endl;
    auto params = core_interface::IndexFactory::DeserializeIndexParamFromJson(
        index_config.as<string>());
    if (!params) return -1;
    if (params->index_type == core_interface::IndexType::kQuantizedGraph) {
      const auto common = config_node["IndexCommon"];
      if (common["QueryType"].as<string>("float") != "float" ||
          common["RetrievalMode"].as<string>("dense") != "dense") {
        LOG_ERROR("QG requires dense FP32 queries");
        return -1;
      }
    }
    index = core_interface::IndexFactory::CreateAndInitIndex(*params);
    if (!index) {
      LOG_ERROR("Failed to create index");
      return -1;
    }
    core_interface::StorageOptions storage_options;
    storage_options.type = core_interface::StorageOptions::StorageType::kMMAP;
    storage_options.create_new = false;
    storage_options.read_only = true;

    int ret = index->open(index_dir, storage_options);
    if (0 != ret) {
      LOG_ERROR("Index open failed with ret %d", ret);
      return -1;
    }

    cout << "Load index done!" << endl;
  } else {
    LOG_ERROR("IndexCommon.IndexConfig is required");
    return -1;
  }

  /*
      QueryConfig:
      QueryParam: '{"ef_search":100,"index_type":"kHNSW"}'
      RefinerConfig:
        ScaleFactor: !!int 2
        ReferenceIndex:
          Config:
     '{"use_id_map":false,"data_type":"DT_FP32","dimension":768,"index_type":"kHNSW","metric_type":"kCosine"}'
          Path: ./cohere_train_vector_1m.2.index
  */

  // QUERY PARAM
  if (auto query_config = config_node["QueryConfig"]; query_config) {
    // QueryConfig.QueryParam
    if (auto query_param_config = query_config["QueryParam"];
        query_param_config) {
      std::cout << "QueryParam: " << query_param_config.as<string>()
                << std::endl;
      query_param = core_interface::IndexFactory::QueryParamDeserializeFromJson<
          core_interface::BaseIndexQueryParam>(
          query_param_config.as<std::string>());
      if (!query_param) {
        LOG_ERROR("Failed to deserialize query params");
        return -1;
      }
    }

    if (index->get_param()->index_type ==
            core_interface::IndexType::kQuantizedGraph &&
        !dynamic_cast<core_interface::QuantizedGraphQueryParam *>(
            query_param.get())) {
      LOG_ERROR("Expected kQuantizedGraph query parameters");
      return -1;
    }

    // QueryConfig.RefinerConfig
    if (auto refiner_config = query_config["RefinerConfig"]; refiner_config) {
      core_interface::Index::Pointer reference_index = nullptr;
      auto refiner_param = std::make_shared<core_interface::RefinerParam>();

      // QueryConfig.RefinerConfig.ScaleFactor
      if (auto scale_factor_config = refiner_config["ScaleFactor"];
          scale_factor_config) {
        auto scale_factor = scale_factor_config.as<float>();
        refiner_param->scale_factor_ = scale_factor;
      } else {
        LOG_ERROR("QueryConfig.RefinerConfig.ScaleFactor config is required");
        return -1;
      }

      // QueryConfig.RefinerConfig.ReferenceIndex
      if (auto reference_index_config = refiner_config["ReferenceIndex"];
          reference_index_config) {
        // QueryConfig.RefinerConfig.ReferenceIndex.Config
        if (auto reference_index_config_config =
                reference_index_config["Config"];
            reference_index_config_config) {
          auto params =
              core_interface::IndexFactory::DeserializeIndexParamFromJson(
                  reference_index_config_config.as<std::string>());

          if (!params) return -1;
          reference_index =
              core_interface::IndexFactory::CreateAndInitIndex(*params);
        } else {
          LOG_ERROR(
              "QueryConfig.RefinerConfig.ReferenceIndex.Config config is "
              "required");
          return -1;
        }

        // QueryConfig.RefinerConfig.ReferenceIndex.Path
        if (auto reference_index_path_config = reference_index_config["Path"];
            reference_index_path_config) {
          auto reference_index_path =
              reference_index_path_config.as<std::string>();
          core_interface::StorageOptions storage_options;
          storage_options.type =
              core_interface::StorageOptions::StorageType::kMMAP;
          storage_options.create_new = false;
          storage_options.read_only = true;

          int ret =
              reference_index->open(reference_index_path, storage_options);
          if (0 != ret) {
            LOG_ERROR("Index open failed with ret %d", ret);
            return -1;
          }

          cout << "Load reference index done!" << endl;
        } else {
          LOG_ERROR(
              "QueryConfig.RefinerConfig.ReferenceIndex.Path is required");
          return -1;
        }
        refiner_param->reference_index = reference_index;
      } else {
        LOG_ERROR(
            "QueryConfig.RefinerConfig.ReferenceIndex section is required");
        return -1;
      }  // QueryConfig.RefinerConfig.ReferenceIndex

      query_param->refiner_param = refiner_param;
    }  // QueryConfig.RefinerConfig
  }  // QUERY PARAM
  return 0;
}

//--------------------------------------------------
// Helper functions for loading tag lists
//--------------------------------------------------
int load_taglists(const std::string &path,
                  std::vector<std::vector<uint64_t>> &id_to_tags_list,
                  std::vector<uint64_t> &tag_key_list) {
  // Load tag lists
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");

  int ret = storage->open(path, false);
  if (ret != 0) {
    LOG_ERROR("Failed to load index with storage %s", storage->name().c_str());
    return ret;
  }

  auto segment_taglist_header = storage->get(TAGLIST_HEADER_SEGMENT_NAME);
  if (!segment_taglist_header) {
    LOG_INFO("No Tag Lists Found!");
    return 0;
  }

  TagListHeader taglist_header;
  IndexStorage::MemoryBlock data_block;
  if (segment_taglist_header->read(0, data_block, sizeof(TagListHeader)) !=
      sizeof(TagListHeader)) {
    LOG_ERROR("Read tag list meta failed");
    return IndexError_ReadData;
  }

  memcpy(&taglist_header, data_block.data(), sizeof(TagListHeader));

  auto segment_taglist_key = storage->get(TAGLIST_KEY_SEGMENT_NAME);
  if (!segment_taglist_key) {
    LOG_ERROR("IndexStorage get segment %s failed",
              TAGLIST_KEY_SEGMENT_NAME.c_str());
    return IndexError_InvalidValue;
  }

  size_t offset = 0;
  for (size_t i = 0; i < taglist_header.num_vecs; ++i) {
    if (segment_taglist_key->read(offset, data_block, sizeof(uint64_t)) !=
        sizeof(uint64_t)) {
      LOG_ERROR("Read tag list key failed");
      return IndexError_ReadData;
    }

    uint64_t key = *reinterpret_cast<const uint64_t *>(data_block.data());
    tag_key_list.push_back(key);

    offset += sizeof(uint64_t);
  }

  auto segment_taglist_data = storage->get(TAGLIST_DATA_SEGMENT_NAME);
  if (!segment_taglist_data) {
    LOG_ERROR("IndexStorage get segment %s failed",
              TAGLIST_DATA_SEGMENT_NAME.c_str());
    return IndexError_InvalidValue;
  }

  std::vector<uint64_t> taglist_offsets;
  offset = 0;
  for (size_t i = 0; i < taglist_header.num_vecs; ++i) {
    if (segment_taglist_data->read(offset, data_block, sizeof(uint64_t)) !=
        sizeof(uint64_t)) {
      LOG_ERROR("Read tag list data failed");
      return IndexError_ReadData;
    }

    uint64_t tag_offset =
        *reinterpret_cast<const uint64_t *>(data_block.data());
    taglist_offsets.push_back(tag_offset);

    offset += sizeof(uint64_t);
  }

  offset = taglist_header.num_vecs * sizeof(uint64_t);
  for (size_t i = 0; i < taglist_header.num_vecs; ++i) {
    if (segment_taglist_data->read(offset, data_block, sizeof(uint64_t)) !=
        sizeof(uint64_t)) {
      LOG_ERROR("Read tag list data failed");
      return IndexError_ReadData;
    }
    offset += sizeof(uint64_t);

    uint64_t tag_count = *reinterpret_cast<const uint64_t *>(data_block.data());

    if (segment_taglist_data->read(offset, data_block,
                                   tag_count * sizeof(uint64_t)) !=
        tag_count * sizeof(uint64_t)) {
      LOG_ERROR("Read tag list data failed");
      return IndexError_ReadData;
    }
    offset += tag_count * sizeof(uint64_t);

    std::vector<uint64_t> tag_list;
    tag_list.reserve(tag_count);
    for (size_t j = 0; j < tag_count; ++j) {
      tag_list.push_back(
          reinterpret_cast<const uint64_t *>(data_block.data())[j]);
    }
    id_to_tags_list.push_back(std::move(tag_list));
  }

  return 0;
}
