// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "fts_temp_directory.h"
#include <cerrno>
#include <filesystem>
#include <rocksdb/env.h>
#include <zvec/ailego/utility/file_helper.h>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace zvec::fts {
namespace {

std::filesystem::path ScratchRoot(const std::string &parent) {
  return ailego::FileHelper::PathFromUtf8(parent) / ".fts-tmp";
}

bool CreatePrivateDirectory(const std::filesystem::path &path,
                            std::error_code &ec) {
#ifdef _WIN32
  return std::filesystem::create_directory(path, ec);
#else
  ec.clear();
  if (::mkdir(path.c_str(), S_IRWXU) == 0) {
    return true;
  }
  if (errno != EEXIST) {
    ec = {errno, std::generic_category()};
  }
  return false;
#endif
}

}  // namespace

Result<std::shared_ptr<FtsTempDirectory>> FtsTempDirectory::Create(
    const std::string &parent) {
  if (parent.empty()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing FTS scratch parent"));
  }
  const auto root = ScratchRoot(parent);
  std::error_code ec;
  CreatePrivateDirectory(root, ec);
  if (ec || !std::filesystem::is_directory(
                std::filesystem::symlink_status(root, ec))) {
    return tl::make_unexpected(
        Status{StatusCode::UNAVAILABLE, "Cannot open FTS scratch directory"});
  }
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    const auto path = root / rocksdb::Env::Default()->GenerateUniqueId();
    if (CreatePrivateDirectory(path, ec)) {
      return std::shared_ptr<FtsTempDirectory>(
          new FtsTempDirectory(path.u8string()));
    }
    if (ec && ec != std::errc::file_exists) {
      return tl::make_unexpected(
          Status{StatusCode::UNAVAILABLE,
                 "Cannot create FTS workspace: " + ec.message()});
    }
  }
  return tl::make_unexpected(
      Status{StatusCode::UNAVAILABLE, "Cannot reserve unique FTS workspace"});
}

FtsTempDirectory::~FtsTempDirectory() {
  std::error_code ec;
  std::filesystem::remove_all(ailego::FileHelper::PathFromUtf8(path_), ec);
  // Failed cleanup can be retried on the next writable open.
}

Status FtsTempDirectory::RemoveAbandoned(const std::string &parent) {
  std::error_code ec;
  // remove_all unlinks a symlink itself and never traverses its target.
  std::filesystem::remove_all(ScratchRoot(parent), ec);
  return ec ? Status{StatusCode::UNAVAILABLE,
                     "Cannot clear FTS scratch: " + ec.message()}
            : Status::OK();
}

}  // namespace zvec::fts
