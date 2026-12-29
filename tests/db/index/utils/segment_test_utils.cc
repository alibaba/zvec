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

#include "segment_test_utils.h"
#include <utility>
#include <zvec/ailego/logger/logger.h>
#include "db/common/typedef.h"
#include "utils.h"

namespace zvec::test {

Status SegmentTestHelper::InsertDoc(const Segment::Ptr &segment,
                                    const CollectionSchema &schema,
                                    const uint64_t start_doc_id,
                                    const uint64_t end_doc_id, bool nullable,
                                    bool upsert, bool batch) {
  for (auto doc_id = start_doc_id; doc_id < end_doc_id; doc_id++) {
    if (segment) {
      Doc new_doc;
      if (nullable) {
        new_doc = TestHelper::CreateDocNull(doc_id, schema);
      } else {
        new_doc = TestHelper::CreateDoc(doc_id, schema);
      }

      Status s;
      if (upsert) {
        s = segment->upsert(new_doc);
        CHECK_RETURN_STATUS(s);
      } else {
        s = segment->insert(new_doc);
        CHECK_RETURN_STATUS(s);
      }
    }
  }
  return Status::OK();
}

Segment::Ptr SegmentTestHelper::CreateWithDoc(
    const std::string &col_path, const CollectionSchema &schema,
    SegmentID segment_id, uint64_t min_doc_id, const IDMap::Ptr &id_map,
    const DeleteStore::Ptr &delete_store,
    const VersionManager::Ptr &version_manager, const SegmentOptions &options,
    uint64_t start_doc_id, uint32_t doc_count, bool nullable, bool upsert) {
  auto result =
      Segment::CreateAndOpen(col_path, schema, segment_id, min_doc_id, id_map,
                             delete_store, version_manager, options);

  if (!result.has_value()) {
    return nullptr;
  }

  auto segment = std::move(result).value();

  auto s = InsertDoc(segment, schema, start_doc_id, start_doc_id + doc_count,
                     nullable, upsert);
  if (!s.ok()) {
    LOG_ERROR("Failed to insert doc, err: %s", s.message().c_str());
    return nullptr;
  }

  return segment;
}

}  // namespace zvec::test
