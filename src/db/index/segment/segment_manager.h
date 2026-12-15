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

#include <future>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include "segment.h"

namespace zvec {
class SegmentManager {
  using Map = std::unordered_map<SegmentID, Segment::Ptr>;

 public:
  using Ptr = std::shared_ptr<SegmentManager>;

  SegmentManager() = default;
  ~SegmentManager() = default;

 public:
  uint32_t segment_count() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return segments_map_.size();
  }

  Status add_segment(Segment::Ptr segment);

  // A single new segment stays invisible under the manager lock until
  // commit. Moving the lock also transfers the sole rollback obligation.
  class PreparedSegmentAdd {
   public:
    PreparedSegmentAdd(PreparedSegmentAdd &&) noexcept = default;
    PreparedSegmentAdd(const PreparedSegmentAdd &) = delete;
    PreparedSegmentAdd &operator=(const PreparedSegmentAdd &) = delete;
    ~PreparedSegmentAdd() {
      if (lock_.owns_lock()) map_.erase(slot_);
    }

   private:
    friend class SegmentManager;
    PreparedSegmentAdd(std::unique_lock<std::shared_mutex> lock, Map &map,
                       Map::iterator slot) noexcept
        : lock_(std::move(lock)), map_(map), slot_(slot) {}

    std::unique_lock<std::shared_mutex> lock_;
    Map &map_;
    Map::iterator slot_;
  };

  Result<PreparedSegmentAdd> prepare_add(const Segment::Ptr &segment);
  void commit_add(PreparedSegmentAdd &&prepared) noexcept;

  // Hold the map lock from snapshot to swap. All segment work is prepared
  // before this point so neither publication nor commit needs a segment lock.
  struct PreparedSegments {
    std::unique_lock<std::shared_mutex> lock;
    Map next;
  };

  Result<PreparedSegments> prepare_update(const std::vector<Segment::Ptr> &add,
                                          const std::vector<SegmentID> &remove);
  void commit_update(PreparedSegments &&prepared) noexcept;

  Status remove_segment(SegmentID segment_id);

  Status destroy_segment(SegmentID segment_id);

  std::vector<Segment::Ptr> get_segments() const;

  std::vector<SegmentMeta::Ptr> get_segments_meta() const;

  Status add_column(const FieldSchema::Ptr &column_schema,
                    const std::string &expression, int concurrency);

  Status alter_column(const std::string &column_name,
                      const FieldSchema::Ptr &new_column_schema,
                      int concurrency);

  Status drop_column(const std::string &column_name);

 private:
  friend struct SegmentPublicationTestPeer;
  inline static thread_local void (*before_prepare_)() = nullptr;
  inline static thread_local void (*before_column_launch_)() = nullptr;

  template <typename Operation>
  Status run_column_tasks(int concurrency, Operation operation);
  static Status drain_column_tasks(std::vector<std::future<Status>> &futures,
                                   Status first);

  // protects segments_map_ against concurrent readers (e.g. queries
  // collecting segments) while segments are added/removed by writes,
  // optimize or DDL operations
  mutable std::shared_mutex mutex_;
  Map segments_map_;
};
}  // namespace zvec
