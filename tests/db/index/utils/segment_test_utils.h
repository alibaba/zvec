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
#include <string>
#include "db/index/segment/segment.h"

namespace zvec::test {

class SegmentTestHelper {
 public:
  static Status InsertDoc(const Segment::Ptr &segment,
                          const CollectionSchema &schema, uint64_t start_doc_id,
                          uint64_t end_doc_id, bool nullable = false,
                          bool upsert = false, bool batch = false);

  static Segment::Ptr CreateWithDoc(const std::string &col_path,
                                    const CollectionSchema &schema,
                                    SegmentID segment_id, uint64_t min_doc_id,
                                    const IDMap::Ptr &id_map,
                                    const DeleteStore::Ptr &delete_store,
                                    const VersionManager::Ptr &version_manager,
                                    const SegmentOptions &options,
                                    uint64_t start_doc_id, uint32_t doc_count,
                                    bool nullable = false, bool upsert = false);
};

}  // namespace zvec::test
