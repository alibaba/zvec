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

#include "version_manager.h"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/status.h>
#include "db/common/durable_file.h"
#include "db/common/file_helper.h"
#include "db/common/typedef.h"
#include "db/common/utils.h"
#include "db/index/common/manifest_codec.h"

namespace zvec {

Status Version::Load(const std::string &path, Version *version) {
  ailego::File reader;
  if (!reader.open(path, true)) {
    LOG_ERROR("Failed to open file: %s", path.c_str());
    return Status::InternalError("Failed to open manifest: ", path);
  }

  const auto size = reader.size();
  std::string encoded(size, '\0');
  if (size == 0 || reader.read(encoded.data(), size) != size) {
    return Status::InternalError("Empty or unreadable manifest: ", path);
  }

  ManifestData manifest;
  auto status = ManifestCodec::Decode(encoded, &manifest);
  if (!status.ok()) {
    LOG_ERROR("Failed to parse manifest from file: %s", path.c_str());
    return Status::InternalError("Failed to parse manifest");
  }

  Version loaded;
  loaded.schema_ = std::move(manifest.schema);
  loaded.enable_mmap_ = manifest.enable_mmap;
  loaded.writing_segment_meta_ = std::move(manifest.writing_segment_meta);
  loaded.id_map_path_suffix_ = manifest.id_map_path_suffix;
  loaded.delete_snapshot_path_suffix_ = manifest.delete_snapshot_path_suffix;
  loaded.next_segment_id_ = manifest.next_segment_id;

  auto &segments = loaded.persisted_segment_metas_map_;
  segments.reserve(manifest.persisted_segment_metas.size());
  for (auto &meta : manifest.persisted_segment_metas) {
    const auto id = meta->id();
    if (!segments.try_emplace(id, std::move(meta)).second) {
      return Status::InternalError("Duplicate segment ID ", id,
                                   " in manifest: ", path);
    }
  }
  *version = std::move(loaded);
  return Status::OK();
}

Status Version::Save(const std::string &path, const Version &version) {
  if (!version.schema_) {
    return Status::InvalidArgument("Cannot save a version without a schema");
  }

  ManifestData manifest;
  manifest.schema = version.schema_;
  manifest.enable_mmap = version.enable_mmap();
  manifest.persisted_segment_metas = version.persisted_segment_metas();
  manifest.writing_segment_meta = version.writing_segment_meta();
  manifest.id_map_path_suffix = version.id_map_path_suffix();
  manifest.delete_snapshot_path_suffix = version.delete_snapshot_path_suffix();
  manifest.next_segment_id = version.next_segment_id();

  std::string encoded;
  auto status = ManifestCodec::Encode(manifest, &encoded);
  if (!status.ok()) {
    LOG_ERROR("Failed to serialize manifest to file: %s", path.c_str());
    return Status::InternalError("Failed to serialize manifest to file");
  }

  const std::string staged_path = path + ".tmp";
  if (FileHelper::FileExists(staged_path) &&
      !FileHelper::RemoveFile(staged_path)) {
    LOG_ERROR("Failed to remove stale staged manifest: %s, err: %s",
              staged_path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to remove stale staged manifest: ",
                                 staged_path);
  }

  // Declared before `writer` so the file handle closes before cleanup on
  // failure or exception (required on Windows).
  struct StagedFileGuard {
    const std::string &staged;
    bool active = false;
    ~StagedFileGuard() noexcept {
      if (!active) return;
      try {
        FileHelper::RemoveFile(staged);
      } catch (...) {
      }
    }
  } staged_guard{staged_path};

  ailego::File writer;
  if (!writer.create_exclusive(staged_path.c_str())) {
    LOG_ERROR("Failed to open file: %s, err: %s", staged_path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to open file: ", path);
  }
  staged_guard.active = true;

  if (before_save_for_test) {
    before_save_for_test();
  }

  if (writer.write(encoded.data(), encoded.size()) != encoded.size()) {
    LOG_ERROR("Failed to write staged manifest: %s, err: %s",
              staged_path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to write staged manifest: ",
                                 staged_path);
  }

  status = DurableFile::Sync(writer, staged_path);
  CHECK_RETURN_STATUS(status);

  if (!writer.close_checked()) {
    LOG_ERROR("Failed to close staged manifest file: %s, err: %s",
              staged_path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to close manifest file: ", path);
  }

  if (!FileHelper::MoveFile(staged_path, path)) {
    LOG_ERROR("Failed to publish manifest file: %s, err: %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to publish manifest file: ", path);
  }
  staged_guard.active = false;

  return Status::OK();
}

Status Version::validate_for_recovery() const {
  if (!writing_segment_meta_ ||
      !writing_segment_meta_->has_writing_forward_block()) {
    return Status::InternalError("Missing writing segment or forward block");
  }

  const auto writing_id = writing_segment_meta_->id();
  if (next_segment_id_ <= writing_id) {
    return Status::InternalError("Invalid next segment ID ", next_segment_id_);
  }

  for (const auto &[id, _] : persisted_segment_metas_map_) {
    if (id == writing_id || id >= next_segment_id_) {
      return Status::InternalError("Invalid persisted segment ID ", id);
    }
  }
  return Status::OK();
}

std::string Version::to_string() const {
  std::ostringstream oss;
  oss << "Version{" << "schema:" << (schema_ ? schema_->to_string() : "null")
      << ",persisted_segment_metas:[";

  size_t i = 0;
  for (const auto &pair : persisted_segment_metas_map_) {
    if (i > 0) oss << ",";
    oss << pair.second->to_string();
    ++i;
  }

  oss << "],writing_segment_meta:";
  if (writing_segment_meta_) {
    oss << writing_segment_meta_->to_string();
  } else {
    oss << "null";
  }

  oss << ",id_map_path_suffix:" << id_map_path_suffix_
      << ",delete_snapshot_path_suffix:" << delete_snapshot_path_suffix_
      << ",next_segment_id:" << next_segment_id_
      << ",enable_mmap:" << enable_mmap_ << "}";
  return oss.str();
}

std::string Version::to_string_formatted(int indent_level) const {
  std::ostringstream oss;
  oss << indent(indent_level) << "Version{\n"
      << indent(indent_level + 1) << "schema: ";

  if (schema_) {
    oss << "\n" << schema_->to_string_formatted(indent_level + 2) << "\n";
  } else {
    oss << "null\n";
  }

  oss << indent(indent_level + 1) << "persisted_segment_metas: [\n";

  size_t i = 0;
  for (const auto &pair : persisted_segment_metas_map_) {
    oss << pair.second->to_string_formatted(indent_level + 2);
    if (i < persisted_segment_metas_map_.size() - 1) {
      oss << ",";
    }
    oss << "\n";
    ++i;
  }

  oss << "\n"
      << indent(indent_level + 1) << "],\n"
      << indent(indent_level + 1) << "writing_segment_meta: ";

  if (writing_segment_meta_) {
    oss << "\n"
        << writing_segment_meta_->to_string_formatted(indent_level + 2) << "\n";
  } else {
    oss << "null\n";
  }

  oss << indent(indent_level + 1)
      << "id_map_path_suffix: " << id_map_path_suffix_ << ",\n"
      << indent(indent_level + 1)
      << "delete_snapshot_path_suffix: " << delete_snapshot_path_suffix_
      << ",\n"
      << indent(indent_level + 1) << "next_segment_id: " << next_segment_id_
      << "\n"
      << indent(indent_level + 1) << "enable_mmap: " << enable_mmap_ << "\n"
      << indent(indent_level) << "}";
  return oss.str();
}

Result<VersionManager::Ptr> VersionManager::Recovery(const std::string &path) {
  namespace fs = std::filesystem;
  auto u8path = ailego::FileHelper::PathFromUtf8(path);
  if (!fs::exists(u8path)) {
    LOG_ERROR("VersionManager::Recovery: path %s does not exist", path.c_str());
    return tl::make_unexpected(
        Status::NotFound("path ", path, " does not exist"));
  }
  if (!fs::is_directory(u8path)) {
    LOG_ERROR("VersionManager::Recovery: path %s is not a directory",
              path.c_str());
    return tl::make_unexpected(
        Status::InvalidArgument("path", path, " is not a directory"));
  }

  std::string prefix = GetFileName(FileID::MANIFEST_FILE);
  std::string manifest_pattern = "^" + prefix + R"(\.(\d+)$)";
  std::regex regex(manifest_pattern);
  std::smatch match;

  uint64_t max_id = UINT64_MAX;
  std::string version_path;

  for (const auto &entry : fs::directory_iterator(u8path)) {
    if (entry.is_regular_file()) {
      std::string filename = entry.path().filename().u8string();
      if (std::regex_match(filename, match, regex)) {
        uint64_t id = std::stoull(match[1].str());
        if (id > max_id || max_id == UINT64_MAX) {
          max_id = id;
          version_path = entry.path().u8string();
        }
      }
    }
  }

  if (max_id == UINT64_MAX) {
    LOG_ERROR("Failed to find the version file in collction_path(%s)",
              path.c_str());
    return tl::make_unexpected(
        Status::NotFound("Failed to find the version file"));
  }

  Version version;
  auto s = Version::Load(version_path, &version);
  CHECK_RETURN_STATUS_EXPECTED(s);

  VersionManager::Ptr manager =
      VersionManager::Ptr(new VersionManager(path, version, max_id + 1));

  return manager;
}

Result<VersionManager::Ptr> VersionManager::Create(
    const std::string &path, const Version &initial_version) {
  VersionManager::Ptr manager =
      VersionManager::Ptr(new VersionManager(path, initial_version));
  return manager;
}

VersionManager::VersionManager(const std::string &path,
                               const Version &initial_version,
                               uint64_t version_id)
    : path_(path), current_version_(initial_version), version_id_(version_id) {}

Version VersionManager::get_current_version() {
  std::lock_guard lock(mtx_);
  return current_version_;
}

Status VersionManager::apply(const Version &version) {
  std::lock_guard lock(mtx_);
  current_version_ = version;
  return Status::OK();
}

Status VersionManager::reset_writing_segment_meta(SegmentMeta::Ptr meta) {
  std::lock_guard lock(mtx_);
  current_version_.reset_writing_segment_meta(meta);
  return Status::OK();
}

Status VersionManager::add_persisted_segment_meta(SegmentMeta::Ptr meta) {
  std::lock_guard lock(mtx_);
  return current_version_.add_persisted_segment_meta(meta);
}

Status VersionManager::remove_persisted_segment_meta(SegmentID id) {
  std::lock_guard lock(mtx_);
  return current_version_.remove_persisted_segment_meta(id);
}

Status VersionManager::flush() {
  std::lock_guard lock(mtx_);
  return save_locked(current_version_);
}

Status VersionManager::commit(Version candidate) {
  std::lock_guard lock(mtx_);
  auto s = save_locked(candidate);
  CHECK_RETURN_STATUS(s);
  static_assert(std::is_nothrow_move_assignable_v<Version>);
  current_version_ = std::move(candidate);
  return Status::OK();
}

Status VersionManager::commit_checkpoint(
    const SegmentMeta::Ptr &writing_meta,
    std::optional<uint32_t> delete_snapshot_suffix) {
  std::lock_guard lock(mtx_);
  // An optimize commit must always see the WAL replay block and deletion
  // snapshot from the same successful checkpoint.
  Version next = current_version_;
  next.reset_writing_segment_meta(writing_meta);
  if (delete_snapshot_suffix) {
    next.set_delete_snapshot_path_suffix(*delete_snapshot_suffix);
  }
  auto s = save_locked(next);
  CHECK_RETURN_STATUS(s);
  current_version_ = std::move(next);
  return Status::OK();
}

Status VersionManager::save_locked(const Version &version) {
  std::string current_path;
  if (version_id_ != 0) {
    current_path =
        FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, version_id_ - 1);
  }

  auto s = Version::Save(
      FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, version_id_),
      version);
  CHECK_RETURN_STATUS(s);
  ++version_id_;

  // Callers still own cleanup guards for the newly committed artifacts.
  // Nothing after Save may unwind through those guards.
  if (!current_path.empty()) {
    try {
      FileHelper::RemoveFile(current_path);
    } catch (...) {
      // Retiring the previous manifest is best effort, even if path
      // conversion fails. Recovery selects the newest manifest.
    }
  }

  return Status::OK();
}


}  // namespace zvec
