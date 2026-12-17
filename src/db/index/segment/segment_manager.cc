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

// segment_manager.cpp
#include "db/index/segment/segment_manager.h"
#include <algorithm>
#include <future>
#include <thread>
#include <vector>
#include <zvec/db/status.h>
#include "db/common/typedef.h"

namespace zvec {

Status SegmentManager::add_segment(Segment::Ptr segment) {
  if (!segment) {
    return Status::InvalidArgument("Segment is null");
  }

  std::unique_lock<std::shared_mutex> lock(mutex_);
  segments_map_[segment->id()] = segment;
  return Status::OK();
}

Status SegmentManager::remove_segment(SegmentID segment_id) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto iter = segments_map_.find(segment_id);
  if (iter == segments_map_.end()) {
    return Status::NotFound("Segment not found");
  }

  segments_map_.erase(segment_id);
  return Status::OK();
}

Status SegmentManager::destroy_segment(SegmentID segment_id) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto iter = segments_map_.find(segment_id);
  if (iter == segments_map_.end()) {
    return Status::NotFound("Segment not found");
  }

  auto s = iter->second->destroy();
  CHECK_RETURN_STATUS(s);

  segments_map_.erase(iter);
  return Status::OK();
}

std::vector<Segment::Ptr> SegmentManager::get_segments() const {
  std::vector<Segment::Ptr> segments;
  {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (auto &pair : segments_map_) {
      segments.push_back(pair.second);
    }
  }
  std::sort(segments.begin(), segments.end(),
            [](Segment::Ptr a, Segment::Ptr b) {
              return a->meta()->min_doc_id() < b->meta()->min_doc_id();
            });
  return segments;
}

std::vector<SegmentMeta::Ptr> SegmentManager::get_segments_meta() const {
  std::vector<SegmentMeta::Ptr> segments_meta;
  {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (auto &pair : segments_map_) {
      segments_meta.push_back(pair.second->meta());
    }
  }

  std::sort(segments_meta.begin(), segments_meta.end(),
            [](SegmentMeta::Ptr a, SegmentMeta::Ptr b) {
              return a->min_doc_id() < b->min_doc_id();
            });

  return segments_meta;
}

std::vector<SegmentMeta::Ptr>
SegmentManager::PreparedColumnBatch::segment_metas() const {
  std::vector<SegmentMeta::Ptr> metas;
  metas.reserve(changes_.size());
  for (const auto &change : changes_) {
    if (change.meta) {
      metas.push_back(change.meta);
    }
  }
  std::sort(metas.begin(), metas.end(),
            [](const SegmentMeta::Ptr &a, const SegmentMeta::Ptr &b) {
              return a->min_doc_id() < b->min_doc_id();
            });
  return metas;
}

void SegmentManager::PreparedColumnBatch::disarm_all() noexcept {
  for (auto &change : changes_) {
    if (change.disarm) {
      change.disarm();
    }
  }
}

void SegmentManager::PreparedColumnBatch::publish_and_retire() {
  // Serial publish: Collection holds schema and write locks, and prepared
  // state swaps do not spawn threads or perform fallible work.
  for (auto &change : changes_) {
    if (change.publish) {
      change.publish();
    }
  }
  for (auto &change : changes_) {
    if (change.retire) {
      change.retire();
    }
  }
  changes_.clear();
}

namespace {
template <typename Prepare>
Status PrepareColumnBatch(const std::vector<Segment::Ptr> &segments,
                          int concurrency,
                          std::vector<Segment::PreparedColumnChange> *changes,
                          Prepare prepare) {
  if (concurrency <= 0) {
    concurrency =
        std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::vector<Segment::PreparedColumnChange> pending(segments.size());
  for (size_t i = 0; i < segments.size(); i += concurrency) {
    std::vector<std::future<Status>> futures;
    const size_t end = std::min(i + concurrency, segments.size());
    futures.reserve(end - i);
    for (size_t j = i; j < end; ++j) {
      futures.emplace_back(std::async(std::launch::async, [&, j]() {
        return prepare(*segments[j], &pending[j]);
      }));
    }
    Status first_error = Status::OK();
    // Always join all futures in this wave before returning so no worker
    // accesses `pending` while it unwinds on failure.
    for (auto &future : futures) {
      auto s = future.get();
      if (first_error.ok() && !s.ok()) {
        first_error = std::move(s);
      }
    }
    if (!first_error.ok()) {
      return first_error;
    }
  }
  *changes = std::move(pending);
  return Status::OK();
}
}  // namespace

Status SegmentManager::prepare_add_column(const FieldSchema::Ptr &column_schema,
                                          const std::string &expression,
                                          int concurrency,
                                          PreparedColumnBatch *batch) {
  auto segments = get_segments();
  for (const auto &segment : segments) {
    auto s = segment->check_add_column_block_id_headroom(column_schema);
    CHECK_RETURN_STATUS(s);
  }
  return PrepareColumnBatch(
      segments, concurrency, &batch->changes_,
      [&](Segment &segment, Segment::PreparedColumnChange *prepared) {
        return segment.add_column(column_schema, expression, {concurrency},
                                  prepared);
      });
}

Status SegmentManager::prepare_alter_column(
    const std::string &column_name, const FieldSchema::Ptr &new_column_schema,
    int concurrency, PreparedColumnBatch *batch) {
  auto segments = get_segments();
  for (const auto &segment : segments) {
    auto s = segment->check_alter_column_block_id_headroom(column_name,
                                                           new_column_schema);
    CHECK_RETURN_STATUS(s);
  }
  return PrepareColumnBatch(
      segments, concurrency, &batch->changes_,
      [&](Segment &segment, Segment::PreparedColumnChange *prepared) {
        return segment.alter_column(column_name, new_column_schema,
                                    {concurrency}, prepared);
      });
}

Status SegmentManager::add_column(const FieldSchema::Ptr &column_schema,
                                  const std::string &expression,
                                  int concurrency) {
  PreparedColumnBatch batch;
  auto s = prepare_add_column(column_schema, expression, concurrency, &batch);
  CHECK_RETURN_STATUS(s);
  batch.disarm_all();
  batch.publish_and_retire();
  return Status::OK();
}

Status SegmentManager::alter_column(const std::string &column_name,
                                    const FieldSchema::Ptr &new_column_schema,
                                    int concurrency) {
  PreparedColumnBatch batch;
  auto s = prepare_alter_column(column_name, new_column_schema, concurrency,
                                &batch);
  CHECK_RETURN_STATUS(s);
  batch.disarm_all();
  batch.publish_and_retire();
  return Status::OK();
}

Status SegmentManager::drop_column(const std::string &column_name) {
  std::vector<Segment::Ptr> segments;
  {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (auto &pair : segments_map_) {
      segments.push_back(pair.second);
    }
  }

  for (auto &segment : segments) {
    auto s = segment->drop_column(column_name);
    CHECK_RETURN_STATUS(s);
  }

  return Status::OK();
}

}  // namespace zvec
