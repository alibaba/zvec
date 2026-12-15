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
#include <new>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>
#include <zvec/db/status.h>
#include "db/common/status_helper.h"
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

Result<SegmentManager::PreparedSegmentAdd> SegmentManager::prepare_add(
    const Segment::Ptr &segment) try {
  if (!segment)
    return tl::make_unexpected(Status::InvalidArgument("Null segment"));
  const auto id = segment->id();
  if (before_prepare_) before_prepare_();
  std::unique_lock lock(mutex_);
  if (segments_map_.size() >= segments_map_.max_size()) {
    return tl::make_unexpected(ResourceExhausted());
  }
  auto [slot, inserted] = segments_map_.emplace(id, segment);
  if (!inserted) {
    return tl::make_unexpected(Status::AlreadyExists("Duplicate segment ", id));
  }
  return PreparedSegmentAdd(std::move(lock), segments_map_, slot);
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
} catch (const std::length_error &) {
  return tl::make_unexpected(ResourceExhausted());
}

void SegmentManager::commit_add(PreparedSegmentAdd &&prepared) noexcept {
  auto lock = std::move(prepared.lock_);
}

Result<SegmentManager::PreparedSegments> SegmentManager::prepare_update(
    const std::vector<Segment::Ptr> &add,
    const std::vector<SegmentID> &remove) try {
  if (before_prepare_) before_prepare_();
  PreparedSegments prepared{std::unique_lock(mutex_), segments_map_};
  for (auto id : remove) {
    if (!prepared.next.erase(id)) {
      return tl::make_unexpected(Status::NotFound("Segment not found: ", id));
    }
  }
  for (const auto &segment : add) {
    if (!segment || !prepared.next.emplace(segment->id(), segment).second) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid new segment"));
    }
  }
  return prepared;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

void SegmentManager::commit_update(PreparedSegments &&prepared) noexcept {
  // Release the lock before the caller drops the old map's last references.
  auto lock = std::move(prepared.lock);
  segments_map_.swap(prepared.next);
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
  std::vector<std::pair<uint64_t, Segment::Ptr>> ordered;
  {
    std::shared_lock lock(mutex_);
    if (segments_map_.empty()) return {};
    if (segments_map_.size() == 1) return {segments_map_.begin()->second};
    ordered.reserve(segments_map_.size());
    for (const auto &entry : segments_map_) {
      ordered.emplace_back(0, entry.second);
    }
  }
  // meta() takes the segment lock. Drop the manager lock before reading it.
  for (auto &[min_id, segment] : ordered) {
    min_id = segment->meta()->min_doc_id();
  }
  std::sort(ordered.begin(), ordered.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  std::vector<Segment::Ptr> segments;
  segments.reserve(ordered.size());
  for (auto &entry : ordered) segments.push_back(std::move(entry.second));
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

Status SegmentManager::drain_column_tasks(
    std::vector<std::future<Status>> &futures, Status first) {
  for (auto &future : futures) {
    Status result;
    try {
      result = future.get();
    } catch (const std::bad_alloc &) {
      result = ResourceExhausted();
    } catch (...) {
      result = {StatusCode::INTERNAL_ERROR, std::string{}};
    }
    if (first.ok() && !result.ok()) first = std::move(result);
  }
  return first;
}

template <typename Operation>
Status SegmentManager::run_column_tasks(int concurrency,
                                        Operation operation) try {
  if (concurrency <= 0) {
    concurrency =
        std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  std::vector<Segment::Ptr> segments;
  {
    std::shared_lock lock(mutex_);
    segments.reserve(segments_map_.size());
    for (const auto &entry : segments_map_) segments.push_back(entry.second);
  }

  // Allocate all future slots before launching. Both a partial launch and a
  // failed worker must drain the batch before staged files can be discarded.
  std::vector<std::future<Status>> futures;
  futures.reserve(std::min<size_t>(concurrency, segments.size()));
  for (size_t i = 0; i < segments.size();) {
    const auto end = i + std::min<size_t>(concurrency, segments.size() - i);
    Status first;
    try {
      for (; i < end; ++i) {
        if (before_column_launch_) before_column_launch_();
        futures.emplace_back(std::async(std::launch::async, operation,
                                        segments[i], concurrency));
      }
    } catch (const std::bad_alloc &) {
      first = ResourceExhausted();
    } catch (const std::system_error &error) {
      first = {error.code() == std::errc::resource_unavailable_try_again
                   ? StatusCode::RESOURCE_EXHAUSTED
                   : StatusCode::INTERNAL_ERROR,
               std::string{}};
    } catch (...) {
      first = {StatusCode::INTERNAL_ERROR, std::string{}};
    }

    first = drain_column_tasks(futures, std::move(first));
    if (!first.ok()) return first;
    futures.clear();
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status SegmentManager::add_column(const FieldSchema::Ptr &column_schema,
                                  const std::string &expression,
                                  int concurrency) {
  return run_column_tasks(concurrency, [&](const Segment::Ptr &segment, int n) {
    return segment->add_column(column_schema, expression, AddColumnOptions{n});
  });
}

Status SegmentManager::alter_column(const std::string &column_name,
                                    const FieldSchema::Ptr &new_column_schema,
                                    int concurrency) {
  return run_column_tasks(concurrency, [&](const Segment::Ptr &segment, int n) {
    return segment->alter_column(column_name, new_column_schema,
                                 AlterColumnOptions{n});
  });
}

Status SegmentManager::drop_column(const std::string &column_name) try {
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
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

}  // namespace zvec
