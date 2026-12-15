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
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/db/status.h>
#include "db/common/file_helper.h"
#include "db/common/reserve_for_append.h"
#include "db/common/status_helper.h"
#include "db/common/typedef.h"
#include "db/index/common/manifest_codec.h"
#include "db/index/common/type_helper.h"

namespace zvec {

Status Version::Load(const std::string &path, Version *version) {
  std::ifstream ifs;
  ailego::FileHelper::OpenIfstream(ifs, path, std::ios::binary);
  if (!ifs.is_open()) {
    LOG_ERROR("Failed to open file: %s", path.c_str());
    return Status::InternalError("Failed to open file");
  }

  // Manifests are small (kilobytes), so reading the whole file at once keeps
  // the decoder simple.
  std::ostringstream buffer;
  buffer << ifs.rdbuf();
  const std::string encoded = buffer.str();

  ManifestData manifest;
  auto status = ManifestCodec::Decode(encoded, &manifest);
  if (!status.ok()) {
    LOG_ERROR("Failed to parse manifest from file: %s", path.c_str());
    return Status::InternalError("Failed to parse manifest");
  }

  version->set_schema(*manifest.schema);

  version->set_enable_mmap(manifest.enable_mmap);

  for (auto &meta : manifest.persisted_segment_metas) {
    version->add_persisted_segment_meta(meta);
  }

  if (manifest.writing_segment_meta) {
    version->reset_writing_segment_meta(manifest.writing_segment_meta);
  }

  version->set_id_map_path_suffix(manifest.id_map_path_suffix);
  version->set_delete_snapshot_path_suffix(
      manifest.delete_snapshot_path_suffix);

  version->set_next_segment_id(manifest.next_segment_id);

  return Status::OK();
}

Status Version::Save(const std::string &path, const Version &version,
                     const WritingSegmentUpdate *update) {
  std::ofstream ofs;
  ailego::FileHelper::OpenOfstream(ofs, path, std::ios::binary);
  if (!ofs.is_open()) {
    LOG_ERROR("Failed to open file: %s, err: %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to open file: %s", path.c_str());
  }

  ManifestData manifest;
  manifest.schema = std::make_shared<CollectionSchema>(version.schema());
  manifest.enable_mmap = version.enable_mmap();
  manifest.persisted_segment_metas = version.persisted_segment_metas();
  manifest.writing_segment_meta =
      update ? update->writing_meta : version.writing_segment_meta();
  manifest.id_map_path_suffix = version.id_map_path_suffix();
  manifest.delete_snapshot_path_suffix = version.delete_snapshot_path_suffix();
  manifest.next_segment_id = version.next_segment_id();

  std::string encoded;
  auto status = ManifestCodec::Encode(manifest, &encoded,
                                      update ? &update->delta : nullptr);
  if (!status.ok()) {
    LOG_ERROR("Failed to serialize manifest to file: %s", path.c_str());
    return Status::InternalError("Failed to serialize manifest to file");
  }

  ofs.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
  ofs.close();
  if (!ofs.good()) {
    LOG_ERROR("Failed to serialize manifest to file: %s", path.c_str());
    return Status::InternalError("Failed to serialize manifest to file");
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

  return Ptr(new VersionManager(path, std::move(version), max_id + 1));
}

namespace {

static_assert(std::is_nothrow_move_assignable_v<Version>);

void IsolateWritingSegmentMeta(Version *version) {
  if (auto writer = version->writing_segment_meta()) {
    version->reset_writing_segment_meta(std::make_shared<SegmentMeta>(*writer));
  }
}

Version PrepareIsolatedVersion(const Version &source) {
  Version prepared = source;
  IsolateWritingSegmentMeta(&prepared);
  return prepared;
}

}  // namespace

Result<VersionManager::Ptr> VersionManager::Create(
    const std::string &path, const Version &initial_version) try {
  return Ptr(new VersionManager(path, PrepareIsolatedVersion(initial_version)));
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(ResourceExhausted());
}

VersionManager::VersionManager(const std::string &path, Version initial_version,
                               uint64_t version_id)
    : path_(path),
      current_version_(std::move(initial_version)),
      version_id_(version_id) {}

Version VersionManager::get_current_version() {
  std::lock_guard lock(mtx_);
  if (before_snapshot_copy_) before_snapshot_copy_();
  return PrepareIsolatedVersion(current_version_);
}

Status VersionManager::apply(const Version &version) try {
  auto prepared = PrepareIsolatedVersion(version);
  std::lock_guard lock(mtx_);
  current_version_ = std::move(prepared);
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status VersionManager::reset_writing_segment_meta(SegmentMeta::Ptr meta) try {
  if (meta) meta = std::make_shared<SegmentMeta>(*meta);
  std::lock_guard lock(mtx_);
  current_version_.reset_writing_segment_meta(std::move(meta));
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status VersionManager::add_persisted_segment_meta(SegmentMeta::Ptr meta) {
  std::lock_guard lock(mtx_);
  return current_version_.add_persisted_segment_meta(meta);
}

Status VersionManager::remove_persisted_segment_meta(SegmentID id) {
  std::lock_guard lock(mtx_);
  return current_version_.remove_persisted_segment_meta(id);
}

Status VersionManager::publish(Version version) try {
  IsolateWritingSegmentMeta(&version);
  std::lock_guard lock(mtx_);
  auto status = flush_unlocked(version);
  if (status.ok()) current_version_ = std::move(version);
  return status;
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status VersionManager::flush() {
  std::lock_guard lock(mtx_);
  return flush_unlocked(current_version_);
}

Status VersionManager::flush_writing_segment(
    const WritingSegmentDelta &delta, const std::function<Status()> &snapshot,
    bool allow_writing_segment_replace, const SegmentMeta *fallback_base) try {
  std::lock_guard lock(mtx_);
  const auto suffix = current_version_.delete_snapshot_path_suffix();
  if (suffix != delta.base_delete_snapshot_suffix) {
    return Status::FailedPrecondition("Stale deletion snapshot");
  }
  if (delta.delete_snapshot_suffix &&
      (!snapshot || *delta.delete_snapshot_suffix != suffix + 1)) {
    return Status::InvalidArgument("Invalid deletion snapshot update");
  }

  auto target = current_version_.writing_segment_meta();
  if (!target || target->id() != delta.segment_id) {
    if (!allow_writing_segment_replace || !fallback_base ||
        !delta.matches(*fallback_base)) {
      return Status::FailedPrecondition("Unexpected writing segment");
    }
    target = std::make_shared<SegmentMeta>(*fallback_base);
  }
  if (!delta.matches(*target)) {
    return Status::FailedPrecondition("Stale writing segment");
  }

  // The manager owns its own copy of just the new blocks. The published
  // prefix is never copied on the normal writer path.
  auto pending = delta;
  auto status = segment_detail::ReserveForAppendN(
      target->persisted_blocks(), pending.appended_blocks.size());
  CHECK_RETURN_STATUS(status);
  if (pending.delete_snapshot_suffix) {
    status = snapshot();
    CHECK_RETURN_STATUS(status);
  }
  const WritingSegmentUpdate update{target, pending};
  status = flush_unlocked(current_version_, &update);
  CHECK_RETURN_STATUS(status);

  std::move(pending).commit(*target);
  current_version_.reset_writing_segment_meta(std::move(target));
  if (delta.delete_snapshot_suffix) {
    current_version_.set_delete_snapshot_path_suffix(
        *delta.delete_snapshot_suffix);
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}

Status VersionManager::flush_unlocked(const Version &version,
                                      const WritingSegmentUpdate *update) try {
  const auto next_path =
      FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, version_id_);
  const auto previous_path =
      version_id_ == 0 ? std::string()
                       : FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE,
                                                  version_id_ - 1);
  const auto temporary = next_path + ".tmp";
  bool published = false;
  auto cleanup = ailego::ScopeGuard::Make([&] {
    if (published) return;
    try {
      (void)FileHelper::RemoveFile(temporary);
    } catch (const std::bad_alloc &) {
      // Recovery ignores the temporary name.
    }
  });
  if (before_save_) before_save_(version);
  auto status = Version::Save(temporary, version, update);
  CHECK_RETURN_STATUS(status);
  if (!ailego::File::Rename(temporary, next_path)) {
    return Status::InternalError("Failed to publish manifest: ", next_path);
  }

  published = true;
  ++version_id_;
  try {
    if (!previous_path.empty()) (void)FileHelper::RemoveFile(previous_path);
  } catch (const std::bad_alloc &) {
    // The new manifest is already authoritative.
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
}


}  // namespace zvec