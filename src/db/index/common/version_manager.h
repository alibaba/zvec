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
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/common/durable_file.h"
#include "db/index/common/meta.h"

namespace zvec {

namespace fts {
class FtsRetirementQueue;
class FtsFileOwner;
class FtsReadBudget;
class FtsWriteBudget;
}  // namespace fts

class Version {
 public:
  using Ptr = std::shared_ptr<Version>;

  Version() = default;

  static Status Load(const std::string &path, Version *version);

  static Status Save(const std::string &path, const Version &version);

  Status validate_for_recovery() const;

  // Independent candidate metadata for preparation before durable commit.
  // SegmentMeta pointers must not alias the currently published version.
  Version clone() const;

  void swap(Version &other) noexcept {
    manifest_owner_.swap(other.manifest_owner_);
    delete_owner_.swap(other.delete_owner_);
    std::swap(requires_commit_record_, other.requires_commit_record_);
    std::swap(writing_protocol_, other.writing_protocol_);
    std::swap(bootstrap_baseline_, other.bootstrap_baseline_);
    std::swap(use_fts_runs_, other.use_fts_runs_);
    schema_.swap(other.schema_);
    std::swap(prefer_sealed_fts_, other.prefer_sealed_fts_);
    std::swap(enable_mmap_, other.enable_mmap_);
    persisted_segment_metas_map_.swap(other.persisted_segment_metas_map_);
    writing_segment_meta_.swap(other.writing_segment_meta_);
    std::swap(id_map_path_suffix_, other.id_map_path_suffix_);
    std::swap(delete_snapshot_path_suffix_, other.delete_snapshot_path_suffix_);
    std::swap(next_segment_id_, other.next_segment_id_);
  }

  void release_pins() noexcept {
    manifest_owner_.reset();
    delete_owner_.reset();
  }

  bool requires_commit_record() const {
    return requires_commit_record_;
  }

  bool writing_protocol() const {
    return writing_protocol_;
  }

  bool use_fts_runs() const {
    return use_fts_runs_;
  }

  void set_use_fts_runs(bool value) {
    use_fts_runs_ = value;
  }

  // Scoped to the calling thread so a test cannot fail unrelated flushes.
  // Runs after the staged manifest file is created and before publication.
  inline static thread_local void (*before_save_for_test)() = nullptr;
  // Optional stage-level durable-file hook on the calling thread for testing
  // post-rename sync errors and commit/cancel races.
  inline static thread_local DurableFile::Hook save_hook_for_test = {};

 public:
  void set_schema(const CollectionSchema &schema) {
    schema_ = std::make_shared<CollectionSchema>(schema);
  }

  const CollectionSchema &schema() const {
    return *schema_;
  }

  void set_prefer_sealed_fts(bool value) {
    prefer_sealed_fts_ = value;
  }

  bool prefer_sealed_fts() const {
    return prefer_sealed_fts_;
  }

  void set_enable_mmap(bool enable_mmap) {
    enable_mmap_ = enable_mmap;
  }

  bool enable_mmap() const {
    return enable_mmap_;
  }

  Status add_persisted_segment_meta(const SegmentMeta::Ptr &meta) {
    if (meta == nullptr) {
      return Status::InvalidArgument("Segment meta is null");
    }
    auto iter = persisted_segment_metas_map_.find(meta->id());
    if (iter != persisted_segment_metas_map_.end()) {
      return Status::InvalidArgument("Segment meta already exists");
    }
    persisted_segment_metas_map_[meta->id()] = meta;
    return Status::OK();
  }

  Status remove_persisted_segment_meta(SegmentID segment_id) {
    auto iter = persisted_segment_metas_map_.find(segment_id);
    if (iter == persisted_segment_metas_map_.end()) {
      return Status::NotFound("Segment meta not found");
    }
    persisted_segment_metas_map_.erase(segment_id);
    return Status::OK();
  }

  Status update_persisted_segment_meta(SegmentMeta::Ptr meta) {
    if (meta == nullptr) {
      return Status::InvalidArgument("Segment meta is null");
    }
    auto iter = persisted_segment_metas_map_.find(meta->id());
    if (iter == persisted_segment_metas_map_.end()) {
      return Status::NotFound("Segment meta not found");
    }
    persisted_segment_metas_map_[meta->id()] =
        std::make_shared<SegmentMeta>(*meta);
    return Status::OK();
  }

  void set_persisted_segment_metas(const std::vector<SegmentMeta::Ptr> &metas) {
    for (auto &meta : metas) {
      persisted_segment_metas_map_[meta->id()] = meta;
    }
  }

  std::vector<SegmentMeta::Ptr> persisted_segment_metas() const {
    std::vector<SegmentMeta::Ptr> segment_metas;
    segment_metas.reserve(persisted_segment_metas_map_.size());
    for (auto &segment_meta : persisted_segment_metas_map_) {
      segment_metas.push_back(segment_meta.second);
    }

    std::sort(segment_metas.begin(), segment_metas.end(),
              [](const SegmentMeta::Ptr &lhs, const SegmentMeta::Ptr &rhs) {
                return lhs->min_doc_id() < rhs->min_doc_id();
              });

    return segment_metas;
  }

  void reset_writing_segment_meta(const SegmentMeta::Ptr &segment_meta) {
    // The writer continues to mutate its blocks between checkpoints.
    writing_segment_meta_ =
        segment_meta ? std::make_shared<SegmentMeta>(*segment_meta) : nullptr;
  }

  SegmentMeta::Ptr writing_segment_meta() const {
    return writing_segment_meta_;
  }

  void set_id_map_path_suffix(uint32_t suffix) {
    id_map_path_suffix_ = suffix;
  }

  uint32_t id_map_path_suffix() const {
    return id_map_path_suffix_;
  }

  void set_delete_snapshot_path_suffix(uint32_t suffix) {
    delete_snapshot_path_suffix_ = suffix;
  }

  uint32_t delete_snapshot_path_suffix() const {
    return delete_snapshot_path_suffix_;
  }

  void set_next_segment_id(SegmentID id) {
    next_segment_id_ = id;
  }

  SegmentID next_segment_id() const {
    return next_segment_id_;
  }

 public:
  bool operator==(const Version &other) const {
    if (*schema_ != *other.schema_ ||
        persisted_segment_metas_map_.size() !=
            other.persisted_segment_metas_map_.size()) {
      return false;
    }

    for (const auto &item : persisted_segment_metas_map_) {
      auto it = other.persisted_segment_metas_map_.find(item.first);
      if (it == other.persisted_segment_metas_map_.end() ||
          *item.second != *it->second) {
        return false;
      }
    }

    return true;
  }

  std::string to_string() const;

  std::string to_string_formatted(int indent_level = 0) const;

 private:
  friend class VersionManager;
  static Result<std::string> Encode(const Version &version, bool gated = false);
  static Status Decode(std::string_view bytes, const std::string &path,
                       Version *version);
  // Metadata snapshots pin the numbered manifest and deletion snapshot.
  // Native index/query owners pin their data files independently.
  std::shared_ptr<fts::FtsFileOwner> manifest_owner_;
  std::shared_ptr<fts::FtsFileOwner> delete_owner_;
  bool requires_commit_record_{false};
  bool writing_protocol_{false};
  bool bootstrap_baseline_{false};
  bool use_fts_runs_{false};
  CollectionSchema::Ptr schema_;
  bool prefer_sealed_fts_{false};
  bool enable_mmap_{false};

  std::unordered_map<SegmentID, SegmentMeta::Ptr> persisted_segment_metas_map_;

  SegmentMeta::Ptr writing_segment_meta_;

  uint32_t id_map_path_suffix_{0};
  uint32_t delete_snapshot_path_suffix_{0};

  SegmentID next_segment_id_{0};
};

// Wrapper of Current Version
class VersionManager {
 public:
  using Ptr = std::shared_ptr<VersionManager>;

  static Result<VersionManager::Ptr> Recovery(const std::string &path);

  static Result<VersionManager::Ptr> Create(const std::string &path,
                                            const Version &initial_version);

 private:
  VersionManager(const std::string &path, const Version &initial_version,
                 uint64_t version_id = 0);

 public:
  Version get_current_version();

  // overwrite the current version
  Status apply(const Version &version);

  Status reset_writing_segment_meta(SegmentMeta::Ptr meta);

  Status add_persisted_segment_meta(SegmentMeta::Ptr meta);

  Status remove_persisted_segment_meta(SegmentID id);

  Status flush();

  Status commit_checkpoint(const SegmentMeta::Ptr &writing_meta,
                           std::optional<uint32_t> delete_snapshot_suffix);

  // Publish a source checkpoint without changing the legacy wire format.
  // Once explicit authority is active, this uses the same commit protocol.
  Status checkpoint(const Version &candidate,
                    const DurableFile::Hook &hook = {});

  // Atomically commit a fully prepared candidate. All new files/readers and
  // the successor writing segment must already be ready. Unlike apply/flush,
  // this leaves current metadata unchanged until the durable commit succeeds.
  Status commit(const Version &candidate, const DurableFile::Hook &hook = {});

  // Caller holds the exclusive collection file lock and has successfully
  // validated the committed stores and WAL. Never call during active
  // preparation or from a read-only open. Unknown names and symlinks are left
  // untouched.
  Status reclaim_unreferenced_files();

  // A rename whose directory sync failed may already be authoritative.
  // Callers must retain all files and refuse dependent writes until reopen.
  bool requires_recovery() const;
  void mark_requires_recovery();
  bool enable_mmap() const {
    std::lock_guard lock(mtx_);
    return current_version_.enable_mmap();
  }
  bool prefer_sealed_fts() const {
    std::lock_guard lock(mtx_);
    return current_version_.prefer_sealed_fts();
  }

  bool uses_commit_record() const {
    std::lock_guard lock(mtx_);
    return explicit_authority_ || current_version_.bootstrap_baseline_;
  }

  const std::shared_ptr<fts::FtsRetirementQueue> &fts_retirement() const {
    return fts_retirement_;
  }
  const std::shared_ptr<fts::FtsReadBudget> &fts_read_budget() const {
    return fts_read_budget_;
  }
  const std::shared_ptr<fts::FtsWriteBudget> &fts_write_budget() const {
    return fts_write_budget_;
  }
  // The writer is selected on create/open and can change during DDL or
  // migration to a new writing segment.
  void select_fts_runs(bool enabled) {
    std::lock_guard lock(mtx_);
    use_fts_runs_ = enabled;
  }
  bool use_fts_runs() const {
    std::lock_guard lock(mtx_);
    return use_fts_runs_;
  }

  void set_id_map_path_suffix(uint32_t suffix) {
    std::lock_guard lock(mtx_);
    if (requires_recovery_) {
      return;
    }
    current_version_.set_id_map_path_suffix(suffix);
  }

  void set_delete_snapshot_path_suffix(uint32_t suffix) {
    std::lock_guard lock(mtx_);
    if (requires_recovery_) {
      return;
    }
    current_version_.set_delete_snapshot_path_suffix(suffix);
  }

  uint32_t delete_snapshot_path_suffix() const {
    std::lock_guard lock(mtx_);
    return current_version_.delete_snapshot_path_suffix();
  }

  void set_next_segment_id(SegmentID id) {
    std::lock_guard lock(mtx_);
    if (requires_recovery_) {
      return;
    }
    current_version_.set_next_segment_id(id);
  }

  void set_enable_mmap(bool enable_mmap) {
    std::lock_guard lock(mtx_);
    if (requires_recovery_) {
      return;
    }
    current_version_.set_enable_mmap(enable_mmap);
  }

 private:
  Status checkpoint_locked(const Version &candidate,
                           const DurableFile::Hook &hook);
  Status commit_locked(const Version &candidate, const DurableFile::Hook &hook);
  Result<uint32_t> reserve_version_id();
  void pin_publication(Version *version, uint32_t manifest_id);
  void publish_version(Version *prepared, uint32_t manifest_id) noexcept;
  const std::string path_;
  Version current_version_;
  mutable std::mutex mtx_;

  uint64_t version_id_ = 0;
  std::optional<uint32_t> committed_id_;
  bool explicit_authority_{false};
  bool requires_recovery_{false};
  std::shared_ptr<fts::FtsRetirementQueue> fts_retirement_;
  std::shared_ptr<fts::FtsReadBudget> fts_read_budget_;
  std::shared_ptr<fts::FtsWriteBudget> fts_write_budget_;
  bool use_fts_runs_{false};
};

}  // namespace zvec
