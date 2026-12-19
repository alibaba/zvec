// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include "db/common/durable_file.h"
#include "db/common/file_helper.h"
#include "db/index/common/meta.h"

namespace zvec {

// A legacy block points directly at RocksDB. An immutable replacement owns a
// private parent: RocksDB checkpoint requires its destination not to exist.
struct ScalarIndexDirectory {
  static constexpr std::string_view kPrefix = "fts.scalar.";
  static constexpr const char *kOwner = ".zvec-scalar-v1";

  static ScalarIndexDirectory ForBlock(const std::string &segment,
                                       const BlockMeta &block) {
    if (!block.managed_scalar_directory_) {
      const auto db = FileHelper::MakeInvertIndexPath(segment, block.id());
      return {db, db};
    }
    auto root = ailego::FileHelper::PathJoin(
        segment, std::string(kPrefix) + std::to_string(block.id()));
    return {root, ailego::FileHelper::PathJoin(root, "db")};
  }

  // Claim the parent atomically before handing any path to RocksDB. Recovery
  // only removes marked directories. A crash before marking can at most
  // leave an empty directory; allocation skips unowned names.
  Status reserve() const {
    if (root == db) {
      return Status::OK();
    }
    auto path = ailego::FileHelper::PathFromUtf8(root);
    std::error_code ec;
    if (!std::filesystem::create_directory(path, ec)) {
      return Status::InternalError("Cannot reserve scalar directory: ", root,
                                   ": ", ec.message());
    }
    ailego::File marker;
    if (!marker.create_exclusive((path / kOwner).u8string().c_str())) {
      std::filesystem::remove(path, ec);
      return Status::InternalError("Cannot mark scalar directory: ", root);
    }
    marker.close();
    // Make the marker durable before the checkpoint or its private DB.tmp
    // can consume disk. The caller syncs the segment before manifest commit.
    auto status = DurableFile::SyncDirectory(root);
    if (!status.ok()) {
      std::filesystem::remove(path / kOwner, ec);
      std::filesystem::remove(path, ec);
    }
    return status;
  }

  std::string root;
  std::string db;
};

}  // namespace zvec
