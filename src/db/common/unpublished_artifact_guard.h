// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <utility>
#include <vector>
#include "db/common/file_helper.h"

namespace zvec {

// Move-only RAII guard for files and directories created before manifest
// publication. Declare before any open handles (indexers, writers, stores,
// segments) so handles close before cleanup removes the paths.
class UnpublishedArtifactGuard {
 public:
  UnpublishedArtifactGuard() = default;
  UnpublishedArtifactGuard(const UnpublishedArtifactGuard &) = delete;
  UnpublishedArtifactGuard &operator=(const UnpublishedArtifactGuard &) =
      delete;

  UnpublishedArtifactGuard(UnpublishedArtifactGuard &&other) noexcept
      : files_(std::move(other.files_)),
        dirs_(std::move(other.dirs_)),
        armed_(other.armed_) {
    other.disarm();
  }

  UnpublishedArtifactGuard &operator=(
      UnpublishedArtifactGuard &&other) noexcept {
    if (this != &other) {
      cleanup();
      files_ = std::move(other.files_);
      dirs_ = std::move(other.dirs_);
      armed_ = other.armed_;
      other.disarm();
    }
    return *this;
  }

  ~UnpublishedArtifactGuard() {
    cleanup();
  }

  void add_file(std::string path) {
    if (!path.empty()) {
      files_.push_back(std::move(path));
      armed_ = true;
    }
  }

  void add_directory(std::string path) {
    if (!path.empty()) {
      dirs_.push_back(std::move(path));
      armed_ = true;
    }
  }

  void adopt(UnpublishedArtifactGuard &&other) {
    if (!other.armed_) {
      other.disarm();
      return;
    }
    for (auto &file : other.files_) {
      add_file(std::move(file));
    }
    for (auto &dir : other.dirs_) {
      add_directory(std::move(dir));
    }
    other.disarm();
  }

  void disarm() noexcept {
    armed_ = false;
    files_.clear();
    dirs_.clear();
  }

  void cleanup() noexcept {
    if (!armed_) {
      return;
    }
    armed_ = false;
    for (auto it = files_.rbegin(); it != files_.rend(); ++it) {
      FileHelper::RemoveFile(*it);
    }
    for (auto it = dirs_.rbegin(); it != dirs_.rend(); ++it) {
      FileHelper::RemoveDirectory(*it);
    }
    files_.clear();
    dirs_.clear();
  }

  bool armed() const noexcept {
    return armed_;
  }

 private:
  std::vector<std::string> files_;
  std::vector<std::string> dirs_;
  bool armed_ = false;
};

}  // namespace zvec
