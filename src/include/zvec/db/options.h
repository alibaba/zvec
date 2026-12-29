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
#include <optional>
#include <string>
#include <vector>

namespace zvec {

const uint32_t DEFAULT_MAX_BUFFER_SIZE = 64 * 1024 * 1024;  // 64M
constexpr uint32_t DEFAULT_WAL_SYNC_INTERVAL_MS = 1000;

struct CollectionOptions {
  // Pending WAL records require a writable open and close before read-only.
  bool read_only_{false};
  bool enable_mmap_{true};  // ignored when load collection
  uint32_t max_buffer_size_{
      DEFAULT_MAX_BUFFER_SIZE};  // ignored when read_only=true
  // Zero disables periodic WAL sync. Explicit sync and checkpoints still run.
  uint32_t wal_sync_interval_ms_{DEFAULT_WAL_SYNC_INTERVAL_MS};

  bool operator==(const CollectionOptions &other) const {
    return read_only_ == other.read_only_ &&
           enable_mmap_ == other.enable_mmap_ &&
           max_buffer_size_ == other.max_buffer_size_ &&
           wal_sync_interval_ms_ == other.wal_sync_interval_ms_;
  }

  bool operator!=(const CollectionOptions &other) const {
    return !(*this == other);
  }

  CollectionOptions() = default;

  CollectionOptions(
      bool read_only, bool enable_mmap,
      uint32_t max_buffer_size = DEFAULT_MAX_BUFFER_SIZE,
      uint32_t wal_sync_interval_ms = DEFAULT_WAL_SYNC_INTERVAL_MS)
      : read_only_(read_only),
        enable_mmap_(enable_mmap),
        max_buffer_size_(max_buffer_size),
        wal_sync_interval_ms_(wal_sync_interval_ms) {}
};

struct SegmentOptions {
  bool read_only_;
  bool enable_mmap_;
  uint32_t max_buffer_size_{DEFAULT_MAX_BUFFER_SIZE};
  uint32_t wal_sync_interval_ms_{DEFAULT_WAL_SYNC_INTERVAL_MS};
};

struct CreateIndexOptions {
  int concurrency_{0};  // default use config.optimize_thread_pool
};

struct OptimizeOptions {
  int concurrency_{0};
  // Purge when the fraction of deleted rows across persisted segments
  // strictly exceeds this value in [0, 1]. Size-based merges still apply.
  double delete_ratio_threshold_{0.3};

  bool valid_delete_ratio_threshold() const {
    return delete_ratio_threshold_ >= 0.0 && delete_ratio_threshold_ <= 1.0;
  }
};

struct AddColumnOptions {
  int concurrency_{0};
};

struct AlterColumnOptions {
  int concurrency_{0};
};

struct IteratorOptions {
  std::optional<std::vector<std::string>> output_fields_;
  bool include_vector_{true};
};

}  // namespace zvec
