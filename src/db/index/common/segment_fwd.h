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

#include <cstdint>
#include <memory>

namespace zvec {

class DeleteStore;
class IDMap;
class Segment;
class VersionManager;

using SegmentID = uint32_t;
using DeleteStorePtr = std::shared_ptr<DeleteStore>;
using IDMapPtr = std::shared_ptr<IDMap>;
using SegmentPtr = std::shared_ptr<Segment>;
using VersionManagerPtr = std::shared_ptr<VersionManager>;

}  // namespace zvec
