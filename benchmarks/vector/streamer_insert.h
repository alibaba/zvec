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

#include "algorithm/flat/flat_utility.h"
#include "algorithm/flat_sparse/flat_sparse_utility.h"
#include "algorithm/hnsw/hnsw_params.h"
#include "algorithm/hnsw_rabitq/hnsw_rabitq_params.h"
#include "algorithm/hnsw_sparse/hnsw_sparse_params.h"
#include "algorithm/vamana/vamana_params.h"
#include "zvec/core/framework/index_streamer.h"

namespace zvec::core {

struct StreamerIdMapParam {
  const char *streamer_name;
  const std::string &param;
};

inline const StreamerIdMapParam kStreamerIdMapParams[] = {
    {"FlatStreamer", PARAM_FLAT_USE_ID_MAP},
    {"FlatSparseStreamer", PARAM_FLAT_SPARSE_USE_ID_MAP},
    {"HnswStreamer", PARAM_HNSW_STREAMER_USE_ID_MAP},
    {"HnswRabitqStreamer", PARAM_HNSW_RABITQ_STREAMER_USE_ID_MAP},
    {"HnswSparseStreamer", PARAM_HNSW_SPARSE_STREAMER_USE_ID_MAP},
    {"VamanaStreamer", PARAM_VAMANA_STREAMER_USE_ID_MAP},
};

inline void SetStreamerIdMap(ailego::Params &params, bool enabled) {
  for (const auto &entry : kStreamerIdMapParams)
    params.set(entry.param, enabled);
}

inline auto MakeStreamerInsert(IndexStreamer &streamer, bool use_id_map) {
  const auto &meta = streamer.meta();
  for (const auto &entry : kStreamerIdMapParams) {
    if (meta.streamer_name() == entry.streamer_name) {
      meta.streamer_params().get(entry.param, &use_id_map);
      break;
    }
  }
  return [&streamer, use_id_map](uint64_t key, auto &&...args) -> int {
    if (use_id_map) return streamer.add_impl(key, args...);
    if (key >= UINT32_MAX) return IndexError_InvalidArgument;
    return streamer.add_with_id_impl(static_cast<uint32_t>(key), args...);
  };
}

}  // namespace zvec::core
