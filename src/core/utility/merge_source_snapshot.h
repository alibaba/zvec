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

#include <zvec/core/framework/index_provider.h>

namespace zvec::core {

// A provider with a fixed view of the source at the time of acquisition.
// The caller retains the streamer's open session while using the provider.
// NotImplemented allows the caller to materialize the existing provider.
class MergeSourceSnapshot {
 public:
  virtual ~MergeSourceSnapshot() = default;
  virtual int create_merge_source_snapshot(
      IndexProvider::Pointer *provider) const = 0;
};

}  // namespace zvec::core
