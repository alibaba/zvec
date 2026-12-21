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
#include <functional>
#include <roaring.hh>
#include "fts_source.h"

namespace zvec::fts {

enum class FtsMergePolicy { kCompact, kRewrite, kCoalesceRuns };

// One budget for the planner and reducer. Source caches and the single active
// legacy position value are separate; the per-input charge covers cursor
// bookkeeping even when a source has no terms.
class FtsMergeBudget {
 public:
  static constexpr uint64_t kInputBytes = 512;
  bool add(uint64_t source_workspace) {
    if (source_workspace > FtsSourceWorkspaceBound(false)) {
      return false;
    }
    const auto charge = source_workspace + kInputBytes;
    if (remaining_ < charge) {
      return false;
    }
    remaining_ -= charge;
    return true;
  }

 private:
  friend class FtsCompactionBudget;
  // Two 64 MiB posting slots and their cursor/array bookkeeping. Long keys
  // share this same total with values, including the key pinned by RocksDB.
  uint64_t remaining_{
      2 * (kFtsLegacyValueBudget + kFtsLegacyCursorWorkspace + kInputBytes)};
};

// The planner starts with SST-only bounds and narrows them only when they
// would prevent a row-compatible group from fitting. Each probe runs at most
// once, including when a rejected input starts the next group.
class FtsCompactionBudget {
 public:
  struct Estimate {
    uint64_t bytes;
    std::function<uint64_t()> measure;
  };
  bool add(Estimate &input);

 private:
  FtsMergeBudget budget_;
  std::vector<Estimate> pending_;
};

// Inputs follow the forward scan order. Deletions use that concatenated row
// domain; no global DocID arithmetic or full remap array is involved. Rewrite
// accepts one input and no purge, preserving its scoring N and row IDs.
// Source readers stay pinned throughout; their caches and the caller-owned
// deletion bitmap are separate from the reducer's bounded term workspace.
Result<format::FieldMetadata> MergeFtsField(
    const std::vector<FtsFieldSource::Ptr> &inputs,
    const roaring::Roaring &deletions, FtsMergePolicy policy,
    format::FieldMetadata metadata, FtsContainerWriter *container,
    uint32_t field_ordinal, BM25Params params = {},
    const std::atomic<bool> *stop_flag = nullptr);

}  // namespace zvec::fts
