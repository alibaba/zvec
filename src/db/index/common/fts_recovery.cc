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

#include <charconv>
#include <filesystem>
#include <set>
#include <string_view>
#include <zvec/ailego/logger/logger.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_file_lifetime.h"
#include "scalar_index_directory.h"
#include "version_manager.h"

namespace zvec {
namespace {

bool Number(std::string_view text, uint64_t maximum) {
  if (text.empty() || text.size() > 20 || (text.size() > 1 && text[0] == '0')) {
    return false;
  }
  uint64_t value = 0;
  auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  return result.ec == std::errc{} && result.ptr == text.data() + text.size() &&
         value <= maximum;
}

bool StripSuffix(std::string_view *text, std::string_view suffix) {
  if (text->size() < suffix.size() ||
      text->substr(text->size() - suffix.size()) != suffix) {
    return false;
  }
  text->remove_suffix(suffix.size());
  return true;
}

bool OwnedRootFile(std::string_view name) {
  if (name == "manifest.current.pending") {
    return true;
  }
  if (name.substr(0, 9) == "manifest.") {
    name.remove_prefix(9);
    StripSuffix(&name, ".pending");
    return Number(name, UINT32_MAX);
  }
  if (name.substr(0, 4) == "del.") {
    name.remove_prefix(4);
    StripSuffix(&name, ".pending");
    return Number(name, UINT32_MAX);
  }
  return false;
}

bool OwnedFtsEntry(std::string_view name, bool directory, bool epoch_wal,
                   bool allow_legacy_files) {
  if (allow_legacy_files && !directory && epoch_wal) {
    auto block = name;
    if (StripSuffix(&block, ".wal") && Number(block, UINT32_MAX)) {
      return true;
    }
  }
  if (!directory && name.substr(0, 10) == "wal.epoch.") {
    return name.substr(10) != "0" && Number(name.substr(10), UINT64_MAX);
  }
  if (name.substr(0, 4) != "fts.") {
    return false;
  }
  name.remove_prefix(4);
  auto separator = name.find('.');
  if (separator == std::string_view::npos ||
      !Number(name.substr(0, separator), UINT32_MAX)) {
    return false;
  }
  name.remove_prefix(separator + 1);
  if (directory) {
    return allow_legacy_files && name == "rocksdb";
  }
  if (!StripSuffix(&name, ".zfts") && !StripSuffix(&name, ".run")) {
    return false;
  }
  separator = name.find('.');
  if (separator == std::string_view::npos ||
      !Number(name.substr(0, separator), UINT64_MAX) ||
      name.substr(0, separator) == "0") {
    return false;
  }
  name.remove_prefix(separator + 1);
  if (name.size() != 32) {
    return false;
  }
  for (const char c : name) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
      return false;
    }
  }
  return true;
}

bool OwnedScalarDirectory(const std::string &directory,
                          const std::string &name) {
  const auto prefix = ScalarIndexDirectory::kPrefix;
  const std::string_view text{name};
  if (text.substr(0, prefix.size()) != prefix ||
      !Number(text.substr(prefix.size()), UINT32_MAX)) {
    return false;
  }
  // An inaccessible or unrelated directory is not evidence of ownership.
  const auto marker = ailego::FileHelper::PathFromUtf8(directory) /
                      ailego::FileHelper::PathFromUtf8(name) /
                      ScalarIndexDirectory::kOwner;
  std::error_code error;
  const auto type = std::filesystem::symlink_status(marker, error);
  return !error && std::filesystem::is_regular_file(type) &&
         std::filesystem::file_size(marker, error) == 0 && !error;
}

bool OwnedIndexEntry(std::string_view name, bool directory, bool writing_block,
                     const CollectionSchema &schema) {
  if (directory) {
    constexpr std::string_view prefix = "scalar.index.";
    if (name.substr(0, prefix.size()) != prefix) {
      return false;
    }
    name.remove_prefix(prefix.size());
    return StripSuffix(&name, ".rocksdb") && Number(name, UINT32_MAX);
  }
  // A writing forward block allocates raw/quantized vector IDs lazily. They
  // have no manifest entries until checkpoint and WAL replay can recreate
  // them. Only a sealed segment has an exhaustive set of vector blocks.
  if (writing_block || !StripSuffix(&name, ".proxima")) {
    return false;
  }
  const auto id = name.rfind('.');
  if (id == std::string_view::npos ||
      !Number(name.substr(id + 1), UINT32_MAX)) {
    return false;
  }
  name = name.substr(0, id);
  if (!StripSuffix(&name, ".index") && !StripSuffix(&name, ".qindex")) {
    return false;
  }
  // Match the complete field, including dots in historical schemas. Files
  // in unrelated user namespaces are not evidence of an interrupted DDL.
  return !name.empty() && schema.get_vector_field(std::string(name)) != nullptr;
}

struct Orphan {
  std::string path;
  bool directory;
  uint64_t bytes;
};

template <class OwnsPath>
Status Collect(const std::string &directory, const std::set<std::string> &keep,
               std::vector<Orphan> *orphans, const OwnsPath &owns_path) {
  std::error_code error;
  std::filesystem::directory_iterator it(
      ailego::FileHelper::PathFromUtf8(directory), error),
      end;
  // Bound one recovery sweep; further leftovers can be collected next open.
  while (!error && it != end && orphans->size() < 4096) {
    const auto status = it->symlink_status(error);
    if (error) {
      break;
    }
    const auto name = it->path().filename().u8string();
    const bool is_directory = std::filesystem::is_directory(status);
    if (!keep.count(name) && !std::filesystem::is_symlink(status) &&
        (is_directory || std::filesystem::is_regular_file(status)) &&
        owns_path(name, is_directory)) {
      const auto bytes =
          is_directory ? fts::FtsFileOwner::DirectoryBytes(it->path(), error)
                       : it->file_size(error);
      if (error) {
        break;
      }
      orphans->push_back({it->path().u8string(), is_directory, bytes});
    }
    it.increment(error);
  }
  return error ? Status::InternalError("Cannot enumerate recovery files: ",
                                       error.message())
               : Status::OK();
}

}  // namespace

Status VersionManager::reclaim_unreferenced_files() {
  std::lock_guard lock(mtx_);
  if (requires_recovery_ || !committed_id_) {
    return Status::FailedPrecondition("Recovery authority is not settled");
  }
  std::vector<Orphan> orphans;
  if (explicit_authority_) {
    std::set<std::string> root_keep{
        "manifest." + std::to_string(*committed_id_),
        "del." +
            std::to_string(current_version_.delete_snapshot_path_suffix())};
    auto status = Collect(path_, root_keep, &orphans,
                          [](const auto &name, bool directory) {
                            return !directory && OwnedRootFile(name);
                          });
    if (!status.ok()) {
      return status;
    }
  }
  auto metas = current_version_.persisted_segment_metas();
  if (current_version_.writing_segment_meta()) {
    metas.push_back(current_version_.writing_segment_meta());
  }
  for (const auto &meta : metas) {
    if (orphans.size() == 4096) {
      break;
    }
    const auto directory = FileHelper::MakeSegmentPath(path_, meta->id());
    std::set<std::string> keep;
    auto keep_path = [&](const std::string &path) {
      keep.insert(ailego::FileHelper::PathFromUtf8(path).filename().u8string());
    };
    for (const auto &block : meta->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR_INDEX) {
        keep_path(ScalarIndexDirectory::ForBlock(directory, block).root);
      } else if (explicit_authority_ &&
                 (block.type() == BlockType::VECTOR_INDEX ||
                  block.type() == BlockType::VECTOR_INDEX_QUANTIZE)) {
        if (block.columns().size() != 1) {
          return Status::InternalError(
              "Invalid committed vector block columns");
        }
        const auto &field = block.columns().front();
        keep_path(
            block.type() == BlockType::VECTOR_INDEX
                ? FileHelper::MakeVectorIndexPath(directory, field, block.id())
                : FileHelper::MakeQuantizeVectorIndexPath(directory, field,
                                                          block.id()));
      }
      if (block.type() != BlockType::FTS_INDEX) {
        continue;
      }
      if (block.fts_writing_) {
        const auto &root = *block.fts_writing_;
        keep.insert("wal.epoch." + std::to_string(root.wal_epoch));
        for (const auto &run : root.runs) {
          keep_path(FileHelper::MakeFtsRunPath(directory, block.id(),
                                               run.generation, run.id));
        }
        continue;
      }
      auto file = block.fts_base_
                      ? FileHelper::MakeCustomFtsPath(
                            directory, block.id(), block.fts_base_->generation,
                            block.fts_base_->base_id)
                      : FileHelper::MakeFtsIndexPath(directory, block.id());
      keep_path(file);
    }
    // A failed first upgrade can leave immutable output beside a mainline
    // collection. Its legacy files remain under legacy recovery authority.
    const bool replaces_block_wal = meta->writing_fts_checkpoint() != nullptr ||
                                    !meta->has_writing_forward_block();
    auto status = Collect(
        directory, keep, &orphans, [&](const auto &name, bool is_directory) {
          return (is_directory && OwnedScalarDirectory(directory, name)) ||
                 OwnedFtsEntry(name, is_directory, replaces_block_wal,
                               explicit_authority_) ||
                 (explicit_authority_ &&
                  OwnedIndexEntry(name, is_directory,
                                  meta->has_writing_forward_block(),
                                  current_version_.schema()));
        });
    if (!status.ok()) {
      return status;
    }
  }
  for (const auto &orphan : orphans) {
    std::string_view name = orphan.path;
    if (StripSuffix(&name, ".pending")) {
      // A manifest writer reuses this private staging name without a reader
      // pin. Only try it during startup; a later unlink could hit a new write.
      std::error_code error;
      std::filesystem::remove(ailego::FileHelper::PathFromUtf8(orphan.path),
                              error);
      if (error) {
        LOG_WARN("Cannot clear manifest staging file %s: %s",
                 orphan.path.c_str(), error.message().c_str());
      }
      continue;
    }
    auto owner = fts_retirement_->track(orphan.path, orphan.directory, true);
    owner->register_bytes(orphan.bytes);
    owner->retire();
  }
  // Failure to remove is deferred by the queue and cannot roll back recovery.
  fts_retirement_->retry();
  return Status::OK();
}

}  // namespace zvec
