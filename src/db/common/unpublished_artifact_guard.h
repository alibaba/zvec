// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <utility>
#include <vector>
#include "db/common/file_helper.h"

namespace zvec {

// RAII guard for files and directories created before manifest
// publication. Declare before any open handles (indexers, writers, stores,
// segments) so handles close before cleanup removes the paths.
class UnpublishedArtifactGuard {
 public:
  UnpublishedArtifactGuard() = default;
  UnpublishedArtifactGuard(const UnpublishedArtifactGuard &) = delete;
  UnpublishedArtifactGuard &operator=(const UnpublishedArtifactGuard &) =
      delete;

  ~UnpublishedArtifactGuard() {
    for (auto it = files_.rbegin(); it != files_.rend(); ++it) {
      FileHelper::RemoveFile(*it);
    }
    for (auto it = dirs_.rbegin(); it != dirs_.rend(); ++it) {
      FileHelper::RemoveDirectory(*it);
    }
  }

  void add_file(std::string path) {
    files_.push_back(std::move(path));
  }

  void add_directory(std::string path) {
    dirs_.push_back(std::move(path));
  }

  // Snapshot creation may leave a partial directory on failure. Never
  // assume ownership of a path that was already there.
  void track_new_directory(const std::string &path) {
    if (!FileHelper::DirectoryExists(path)) {
      add_directory(path);
    }
  }

  // A successful build belongs to its enclosing task until publication.
  // Direct segment callers without a task take ownership immediately.
  void release_to(UnpublishedArtifactGuard *parent) {
    if (parent) {
      for (auto &file : files_) parent->add_file(std::move(file));
      for (auto &dir : dirs_) parent->add_directory(std::move(dir));
    }
    disarm();
  }

  void disarm() noexcept {
    files_.clear();
    dirs_.clear();
  }

 private:
  std::vector<std::string> files_;
  std::vector<std::string> dirs_;
};

}  // namespace zvec
