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
#include <set>
#include <thread>
#include <vector>
#include <ailego/pattern/defer.h>
#include <zvec/db/status.h>
#include "db/common/typedef.h"

namespace zvec {

Status SegmentManager::switch_fts_writer(
    Segment::Ptr *writing, const VersionManager::Ptr &versions,
    const PrepareFtsSuccessor &prepare_successor, const DurableFile::Hook &hook,
    const std::atomic<bool> *stop_flag) {
  if (!writing || !*writing || !versions || !prepare_successor) {
    return Status::InvalidArgument("Missing FTS switch resource");
  }
  if (versions->requires_recovery()) {
    return Status::FailedPrecondition("Uncertain manifest; reopen required");
  }
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    return Status::Cancelled();
  }
  // An aborted switch must free its private successor before a retry.
  AILEGO_DEFER([&] { versions->fts_retirement()->retry(); });
  // Allocate the new manager contents before the durable commit. Collection
  // write/schema exclusion keeps this snapshot current until publication.
  decltype(segments_map_) prepared_segments;
  {
    std::shared_lock lock(mutex_);
    prepared_segments = segments_map_;
  }
  if (prepared_segments.count((*writing)->id()) != 0) {
    return Status::FailedPrecondition("Writing segment is already persisted");
  }
  // The first authority record also references older, legacy segments. Make
  // those files durable before upgrading the collection's commit protocol.
  if (!versions->uses_commit_record()) {
    for (const auto &entry : prepared_segments) {
      CHECK_RETURN_STATUS(entry.second->checkpoint_for_fts(hook));
    }
  }
  auto prepared = (*writing)->prepare_fts_seal(hook);
  if (!prepared) {
    return prepared.error();
  }
  if (prepared->metadata->max_doc_id() == UINT64_MAX) {
    return Status{StatusCode::RESOURCE_EXHAUSTED, "Document ID exhausted"};
  }
  prepared_segments.emplace((*writing)->id(), *writing);
  auto successor = prepare_successor(prepared->metadata->max_doc_id() + 1);
  if (!successor) {
    return successor.error();
  }
  auto next = std::move(successor->segment);
  if (!next || next == *writing || prepared_segments.count(next->id()) != 0 ||
      next->doc_count_snapshot() != 0 ||
      successor->next_segment_id <= next->id()) {
    return Status::InvalidArgument("Invalid private FTS successor");
  }
  auto discard_successor = [&]() {
    auto status = next->destroy();
    if (!status.ok()) {
      LOG_WARN("Failed to discard FTS successor: %s", status.message().c_str());
    }
  };
  auto status = next->checkpoint_for_fts();
  if (!status.ok()) {
    discard_successor();
    return status;
  }
  auto candidate = versions->get_current_version();
  status = candidate.add_persisted_segment_meta(prepared->metadata);
  if (!status.ok()) {
    discard_successor();
    return status;
  }
  candidate.reset_writing_segment_meta(next->meta());
  if (next->meta()->writing_fts_checkpoint()) {
    candidate.set_use_fts_runs(true);
    candidate.set_prefer_sealed_fts(true);
  }
  candidate.set_next_segment_id(successor->next_segment_id);
  if (stop_flag && stop_flag->load(std::memory_order_relaxed)) {
    discard_successor();
    return Status::Cancelled();
  }
  status = versions->commit(candidate, hook);
  if (!status.ok()) {
    if (versions->requires_recovery()) {
      // Recovery may select this candidate: retain both generations and the
      // empty successor, with the existing writer frozen by VersionManager.
      prepared->preserve_files();
    } else {
      discard_successor();
    }
    return status;
  }
  (*writing)->publish_fts_seal(std::move(*prepared));
  {
    std::unique_lock lock(mutex_);
    segments_map_.swap(prepared_segments);
  }
  writing->swap(next);
  return Status::OK();
}

Status SegmentManager::add_segment(Segment::Ptr segment) {
  if (!segment) {
    return Status::InvalidArgument("Segment is null");
  }

  std::unique_lock<std::shared_mutex> lock(mutex_);
  segments_map_[segment->id()] = segment;
  return Status::OK();
}

Result<std::unique_ptr<SegmentManager::PreparedUpdate>>
SegmentManager::prepare_update(const std::vector<Segment::Ptr> &additions,
                               const std::vector<SegmentID> &removals) const {
  auto prepared = std::make_unique<PreparedUpdate>();
  {
    std::shared_lock lock(mutex_);
    prepared->segments_ = segments_map_;
  }
  for (auto id : removals) {
    auto found = prepared->segments_.find(id);
    if (found == prepared->segments_.end()) {
      return tl::make_unexpected(Status::NotFound("Missing retired segment"));
    }
    prepared->retired_.push_back(found->second);
    prepared->segments_.erase(found);
  }
  std::set<SegmentID> added;
  for (const auto &segment : additions) {
    if (!segment || !added.insert(segment->id()).second ||
        std::find(removals.begin(), removals.end(), segment->id()) !=
            removals.end()) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid segment update"));
    }
    auto previous = prepared->segments_.find(segment->id());
    if (previous != prepared->segments_.end() && previous->second != segment) {
      auto files = previous->second->prepare_index_retirement(*segment->meta());
      if (!files) {
        return tl::make_unexpected(files.error());
      }
      prepared->retired_files_.insert(prepared->retired_files_.end(),
                                      files->begin(), files->end());
    }
    prepared->segments_[segment->id()] = segment;
  }
  return prepared;
}

void SegmentManager::publish_update(std::unique_ptr<PreparedUpdate> update) {
  {
    std::unique_lock lock(mutex_);
    segments_map_.swap(update->segments_);
  }
  for (const auto &segment : update->retired_) {
    auto status = segment->destroy();
    if (!status.ok()) {
      // The committed map remains authoritative; failed cleanup never rolls
      // it back. The segment owner retains the directory until its last user.
      LOG_WARN("Failed to retire committed segment: %s",
               status.message().c_str());
    }
  }
  for (const auto &file : update->retired_files_) {
    file->retire();
  }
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
  // Each change retains its position in the sorted get_segments() result.
  return metas;
}

void SegmentManager::PreparedColumnBatch::disarm_all() noexcept {
  for (auto &change : changes_) {
    if (change.disarm) {
      change.disarm();
    }
  }
}

void SegmentManager::PreparedColumnBatch::publish_all() noexcept {
  // Serial publish: Collection holds schema and write locks, and prepared
  // state swaps do not spawn threads, release replaced handles, or allocate.
  for (auto &change : changes_) {
    if (change.publish) {
      change.publish();
    }
  }
}

void SegmentManager::PreparedColumnBatch::rebuild_read_states() noexcept {
  for (auto &change : changes_) {
    if (change.rebuild_read_state) {
      change.rebuild_read_state();
    }
  }
}

void SegmentManager::PreparedColumnBatch::release_replaced_handles() noexcept {
  for (auto &change : changes_) {
    if (change.release_handles) {
      change.release_handles();
    }
  }
}

void SegmentManager::PreparedColumnBatch::retire_artifacts() noexcept {
  for (auto &change : changes_) {
    if (change.retire) {
      change.retire();
    }
  }
  changes_.clear();
}

void SegmentManager::PreparedColumnBatch::publish_and_retire() noexcept {
  publish_all();
  rebuild_read_states();
  release_replaced_handles();
  retire_artifacts();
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

Status SegmentManager::prepare_drop_column(const std::string &column_name,
                                           PreparedColumnBatch *batch) {
  for (const auto &segment : get_segments()) {
    auto s = segment->drop_column(column_name, &batch->changes_.emplace_back());
    CHECK_RETURN_STATUS(s);
  }
  return Status::OK();
}

}  // namespace zvec
