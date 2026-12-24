// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>

namespace zvec::core {

// Both mapping initialization and storage admission can fail after creating
// the file. Neither path may throw from its rollback guard.
inline void RemoveIncompleteIndexFile(
    int dir_fd, const std::string &path,
    const ailego::File::Identity &created) noexcept {
  if (!created.valid || ailego::File::DeleteIfSameAt(dir_fd, path, created))
    return;
  try {
    LOG_ERROR("Failed to remove incomplete index file %s", path.c_str());
  } catch (...) {
    // The logger can allocate while handling an out-of-memory failure.
  }
}

}  // namespace zvec::core
