// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <list>
#include <string>
#include <utility>
#include "db/common/file_helper.h"

namespace zvec {

// RAII guard for files and directories created before manifest
// publication. Declare before any open handles (indexers, writers, stores,
// segments) so handles close before cleanup removes the paths.
template <typename FileOps>
class BasicUnpublishedArtifactGuard {
 public:
  BasicUnpublishedArtifactGuard() = default;

  // Constructing the empty lists can allocate sentinel nodes on MSVC.
  explicit BasicUnpublishedArtifactGuard(
      const BasicUnpublishedArtifactGuard *parent)
      : pending_index_unlinks_(parent ? parent->pending_index_unlinks_
                                      : nullptr) {}
  BasicUnpublishedArtifactGuard(const BasicUnpublishedArtifactGuard &) = delete;
  BasicUnpublishedArtifactGuard &operator=(
      const BasicUnpublishedArtifactGuard &) = delete;

  // Optimize owns the retry list for the lifetime of all nested build guards.
  void set_pending_index_unlinks(std::list<std::string> *pending) noexcept {
    pending_index_unlinks_ = pending;
  }

  ~BasicUnpublishedArtifactGuard() noexcept {
    // Path conversion can allocate. Keep cleaning up even during unwinding.
    for (auto it = files_.end(); it != files_.begin();) {
      --it;
      try {
        if (!pending_index_unlinks_) {
          FileOps::RemoveFile(*it);
        } else if (!FileOps::RemoveUnpublishedIndex(
                       ailego::FileHelper::PathFromUtf8(*it))) {
          it = files_.erase(it);
        }
      } catch (...) {
      }
    }
    if (pending_index_unlinks_) {
      // Only failed paths remain. Queue them without allocating during unwind.
      pending_index_unlinks_->splice(pending_index_unlinks_->end(), files_);
    }
    for (auto it = dirs_.rbegin(); it != dirs_.rend(); ++it) {
      try {
        FileOps::RemoveDirectory(*it);
      } catch (...) {
      }
    }
  }

  // Pre-allocates the list node and path before a filesystem operation so
  // arming after success cannot throw. Unarmed entries never delete.
  class PendingDirectory {
   public:
    explicit PendingDirectory(std::string path) {
      entry_.push_back(std::move(path));
    }
    PendingDirectory(const PendingDirectory &) = delete;
    PendingDirectory &operator=(const PendingDirectory &) = delete;
    PendingDirectory(PendingDirectory &&) noexcept = default;
    PendingDirectory &operator=(PendingDirectory &&) noexcept = default;

   private:
    friend class BasicUnpublishedArtifactGuard;
    std::list<std::string> entry_;
  };

  static PendingDirectory prepare_directory(std::string path) {
    return PendingDirectory(std::move(path));
  }

  void arm(PendingDirectory &pending) noexcept {
    dirs_.splice(dirs_.end(), pending.entry_);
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
    if (!FileOps::DirectoryExists(path)) {
      add_directory(path);
    }
  }

  // A successful build belongs to its enclosing task until publication.
  // Direct segment callers without a task take ownership immediately.
  void release_to(BasicUnpublishedArtifactGuard *parent) noexcept {
    if (!parent) {
      disarm();
      return;
    }
    if (parent == this) return;
    // Transfer existing nodes without allocating or moving individual paths.
    parent->files_.splice(parent->files_.end(), files_);
    parent->dirs_.splice(parent->dirs_.end(), dirs_);
  }

  void disarm() noexcept {
    files_.clear();
    dirs_.clear();
  }

 private:
  std::list<std::string> *pending_index_unlinks_{nullptr};
  std::list<std::string> files_;
  std::list<std::string> dirs_;
};

using UnpublishedArtifactGuard = BasicUnpublishedArtifactGuard<FileHelper>;

}  // namespace zvec
