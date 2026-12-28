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

#include <utility>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_helper.h>

namespace zvec::core {

// An untrained HNSW can persist document slots, but never live vectors.
// A missing model without this marker is a damaged index.
inline const std::string kPendingModel = "pending_quantizer_training";

inline bool NeedsTraining(const IndexMeta &meta) {
  return meta.attributes().get_as_bool(kPendingModel);
}

// Record the effective default as well as an explicitly selected mode.
inline bool SetStreamerKeyMode(IndexMeta *meta, const char *name,
                               uint32_t revision, ailego::Params params,
                               const std::string &option) {
  bool mapped = true;
  params.get(option, &mapped);
  params.set(option, mapped);
  meta->set_streamer(name, revision, std::move(params));
  return mapped;
}

inline bool StreamerKeyModeMatches(const IndexMeta &meta,
                                   const std::string &option, bool mapped) {
  const auto &params = meta.streamer_params();
  // Older files may carry no record of the addressing mode.
  if (!params.has(option)) return true;
  bool stored;
  if (!params.get(option, &stored)) {
    LOG_ERROR("Invalid stored streamer option %s", option.c_str());
    return false;
  }
  if (stored == mapped) return true;
  LOG_ERROR("Reopen this index with %s=%s (requested %s)", option.c_str(),
            stored ? "true" : "false", mapped ? "true" : "false");
  return false;
}

// Check the address space before the entity can modify storage or interpret
// keys.
inline int ReadStreamerMeta(IndexStorage *storage, const std::string &option,
                            bool mapped, IndexMeta *meta, bool *new_index) {
  if (!storage) return IndexError_InvalidArgument;
  const int ret = IndexHelper::DeserializeFromStorage(storage, meta);
  *new_index = ret == IndexError_NoExist;
  if (*new_index) return 0;
  if (ret != 0) {
    LOG_ERROR("Failed to read streamer metadata: %s", IndexError::What(ret));
    return ret;
  }
  return StreamerKeyModeMatches(*meta, option, mapped) ? 0
                                                       : IndexError_Mismatch;
}

}  // namespace zvec::core
