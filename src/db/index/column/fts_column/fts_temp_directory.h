// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <zvec/db/status.h>

namespace zvec::fts {

// Private scratch for one operation. Release all native handles before the
// last owner. Only published files can be referenced by a manifest or reader.
class FtsTempDirectory {
 public:
  static Result<std::shared_ptr<FtsTempDirectory>> Create(
      const std::string &parent);
  // The collection holds its exclusive file lock and has not started replay.
  static Status RemoveAbandoned(const std::string &parent);
  ~FtsTempDirectory();
  FtsTempDirectory(const FtsTempDirectory &) = delete;
  FtsTempDirectory &operator=(const FtsTempDirectory &) = delete;
  const std::string &path() const {
    return path_;
  }

 private:
  explicit FtsTempDirectory(std::string path) : path_(std::move(path)) {}
  std::string path_;
};

}  // namespace zvec::fts
