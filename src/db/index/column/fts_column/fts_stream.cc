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

#include "fts_stream.h"
#include <algorithm>
#include <filesystem>
#include <limits>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/utility/file_helper.h>
#include "fts_temp_directory.h"

namespace zvec::fts {
namespace {

Status IoError() {
  return {StatusCode::UNAVAILABLE, "FTS temporary section I/O failed"};
}

#ifdef _WIN32
constexpr uint64_t kOffsetLimit = INT64_MAX;
#else
constexpr uint64_t kOffsetLimit = std::numeric_limits<off_t>::max();
#endif

}  // namespace

Result<std::unique_ptr<FtsSpool>> FtsSpool::Create(
    const std::shared_ptr<FtsSpoolWorkspace> &workspace) {
  if (!workspace) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS spool needs a workspace"));
  }
  return std::unique_ptr<FtsSpool>(new FtsSpool(workspace));
}

Result<std::shared_ptr<FtsSpoolWorkspace>> FtsSpoolWorkspace::Create(
    const std::string &parent, uint64_t bytes, uint32_t files) {
  auto directory = FtsTempDirectory::Create(parent);
  if (!directory) {
    return tl::make_unexpected(directory.error());
  }
  return std::shared_ptr<FtsSpoolWorkspace>(
      new FtsSpoolWorkspace(std::move(*directory), bytes, files));
}

const std::string &FtsSpoolWorkspace::directory() const {
  return owner_->path();
}

Result<uint64_t> FtsSpoolWorkspace::AvailableBytes(
    const std::string &directory) {
  std::error_code error;
  const auto space = std::filesystem::space(
      ailego::FileHelper::PathFromUtf8(directory), error);
  if (error) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot measure FTS workspace space: ", error.message()));
  }
  return space.available;
}

Status FtsSpool::open_backing(bool create) {
  if (create && workspace_->files_left_ == 0) {
    return {StatusCode::RESOURCE_EXHAUSTED, "FTS temporary file limit reached"};
  }
  // A single encoder owns this workspace. Cycle through a fixed number of
  // open files even when a large merge has a row table for every input.
  auto &slots = workspace_->open_streams_;
  auto slot = std::find(slots.begin(), slots.end(), nullptr);
  if (slot == slots.end()) {
    auto *victim = slots.front();
    std::rotate(slots.begin(), slots.begin() + 1, slots.end());
    slot = slots.end() - 1;
    *slot = nullptr;
    const auto closed = std::fclose(victim->file_);
    victim->file_ = nullptr;
    if (closed != 0) {
      return victim->status_ = IoError();
    }
  }
  auto path = create ? ailego::FileHelper::PathJoin(
                           workspace_->directory(),
                           std::to_string(workspace_->next_file_++))
                     : path_;
  const auto native = ailego::FileHelper::PathFromUtf8(path);
#ifdef _WIN32
  file_ = _wfopen(native.c_str(), create ? L"w+bx" : L"r+b");
#else
  file_ = std::fopen(native.c_str(), create ? "w+bx" : "r+b");
#endif
  if (!file_) {
    return IoError();
  }
  *slot = this;
  if (create) {
    path_ = std::move(path);
    --workspace_->files_left_;
  }
  position_ = 0;
  writing_ = true;
  return Status::OK();
}

Status FtsSpool::spill() {
  auto status = open_backing(true);
  if (!status.ok()) {
    return status;
  }
  if (std::fwrite(memory_.data(), 1, memory_.size(), file_) != memory_.size()) {
    return IoError();
  }
  workspace_->stats_.written_bytes += memory_.size();
  position_ = memory_.size();
  std::string().swap(memory_);
  return Status::OK();
}

FtsSpool::~FtsSpool() {
  std::error_code error;
  if (file_) {
    std::fclose(file_);
    auto &slots = workspace_->open_streams_;
    std::replace(slots.begin(), slots.end(), this,
                 static_cast<FtsSpool *>(nullptr));
  }
  if (!path_.empty()) {
    ++workspace_->files_left_;
    std::filesystem::remove(ailego::FileHelper::PathFromUtf8(path_), error);
  }
  if (!error) {
    workspace_->bytes_left_ += charged_;
  }
}

Status FtsSpool::seek(uint64_t offset, bool writing) {
  if (!status_.ok()) {
    return status_;
  }
  if (offset > kOffsetLimit) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            "FTS temporary section exceeds platform offset limit"};
  }
  if (!file_) {
    status_ = open_backing(false);
    if (!status_.ok()) {
      return status_;
    }
  }
  // Consecutive appends/reads keep stdio buffering intact. Switching between
  // reading and writing still requires positioning, even at the same offset.
  if (position_ == offset && writing_ == writing) {
    return Status::OK();
  }
#ifdef _WIN32
  const int result = _fseeki64(file_, static_cast<int64_t>(offset), SEEK_SET);
#else
  const int result = fseeko(file_, static_cast<off_t>(offset), SEEK_SET);
#endif
  if (result != 0) {
    return status_ = IoError();
  }
  position_ = offset;
  writing_ = writing;
  return Status::OK();
}

Status FtsSpool::append(std::string_view bytes) {
  if (!status_.ok()) {
    return status_;
  }
  if (!format::ValidRange(size_, bytes.size(), kOffsetLimit)) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            "FTS temporary section exceeds platform offset limit"};
  }
  if (!workspace_->take(bytes.size())) {
    return status_ = {StatusCode::RESOURCE_EXHAUSTED,
                      "FTS temporary space exhausted"};
  }
  charged_ += bytes.size();
  // Small streams never open a descriptor. Charge logical bytes before
  // choosing the backing so spilling cannot bypass admission.
  if (!file_ && path_.empty()) {
    if (size_ + bytes.size() <= 8192) {
      memory_.append(bytes);
      size_ += bytes.size();
      return Status::OK();
    }
    status_ = spill();
    if (!status_.ok()) {
      return status_;
    }
  }
  auto status = seek(size_, true);
  if (!status.ok()) {
    return status;
  }
  if (std::fwrite(bytes.data(), 1, bytes.size(), file_) != bytes.size()) {
    return status_ = IoError();
  }
  workspace_->stats_.written_bytes += bytes.size();
  size_ += bytes.size();
  position_ += bytes.size();
  return Status::OK();
}

Status FtsSpool::overwrite(uint64_t offset, std::string_view bytes) {
  if (!format::ValidRange(offset, bytes.size(), size_)) {
    return Status::InvalidArgument("Invalid FTS temporary section range");
  }
  if (!file_ && path_.empty() && status_.ok()) {
    memory_.replace(static_cast<size_t>(offset), bytes.size(), bytes);
    return Status::OK();
  }
  auto status = seek(offset, true);
  if (!status.ok()) {
    return status;
  }
  if (std::fwrite(bytes.data(), 1, bytes.size(), file_) != bytes.size()) {
    return status_ = IoError();
  }
  workspace_->stats_.written_bytes += bytes.size();
  position_ += bytes.size();
  return Status::OK();
}

Result<std::string> FtsSpool::read(uint64_t offset, size_t length) {
  if (length > 65536) {
    return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                      "FTS spool read exceeds workspace"));
  }
  if (!format::ValidRange(offset, length, size_)) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS temporary section range"));
  }
  if (!file_ && path_.empty() && status_.ok()) {
    return memory_.substr(static_cast<size_t>(offset), length);
  }
  auto status = seek(offset, false);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  std::string bytes(length, '\0');
  if (std::fread(bytes.data(), 1, length, file_) != length) {
    return tl::make_unexpected(status_ = IoError());
  }
  workspace_->stats_.read_bytes += length;
  position_ += length;
  return bytes;
}

Status FtsSpool::copy_to(FtsContainerWriter *container,
                         const std::string &section, std::string_view header) {
  if (!status_.ok()) {
    return status_;
  }
  auto status = container->begin_section(section);
  if (status.ok()) {
    status = container->append(header);
  }
  for (uint64_t offset = 0; status.ok() && offset < size_;) {
    const auto length =
        static_cast<size_t>(std::min<uint64_t>(16384, size_ - offset));
    auto bytes = read(offset, length);
    if (!bytes) {
      return bytes.error();
    }
    status = container->append(*bytes);
    offset += length;
  }
  return status.ok() ? container->end_section() : status;
}

Result<std::unique_ptr<FtsSectionReader>> FtsSectionReader::Open(
    FtsContainerReader::Pointer container, const std::string &section) {
  if (!container) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing FTS container"));
  }
  const auto *metadata = container->find_section(section);
  if (!metadata) {
    return tl::make_unexpected(
        Status::InternalError("Missing FTS section: ", section));
  }
  std::unique_ptr<FtsSectionReader> reader(new FtsSectionReader);
  reader->owner_ = std::move(container);
  reader->name_ = section;
  reader->size_ = metadata->length;
  reader->window_granule_ = reader->owner_->metadata().layout_granule;
  if (reader->owner_->buffer_pool_) {
    // Only paged reads need the physical origin. Storage::get creates a
    // segment handle, so avoid a throwaway handle for every mapped cursor.
    const auto physical = reader->owner_->storage_->get(section);
    if (!physical) {
      return tl::make_unexpected(
          Status::InternalError("Missing FTS section storage: ", section));
    }
    reader->window_granule_ = ailego::kVectorPageSize;
    reader->section_page_offset_ =
        physical->data_offset() % ailego::kVectorPageSize;
  }
  return reader;
}

Result<std::string_view> FtsSectionReader::refill(uint64_t offset,
                                                  size_t length) {
  if (!format::ValidRange(offset, length, size_)) {
    return tl::make_unexpected(
        Status::InternalError("Invalid FTS section reference"));
  }
  if (length > 65536) {
    return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                      "FTS section read exceeds workspace"));
  }
  if (length == 0) {
    return std::string_view{};
  }
  cache_ = {};
  // Buffer windows follow native backing-file pages, clipped to the
  // section. Mapped views need no page pins or cross-page copies and keep
  // their section-relative layout windows.
  const uint64_t page = window_granule_;
  uint64_t within = offset % page + section_page_offset_;
  if (within >= page) {
    within -= page;
  }
  cache_start_ = offset - std::min(offset, within);
  uint64_t end = offset + length;
  if (owner_->paged_queries() && length > page - within) {
    // A straddling record cannot borrow one native page. Copy just the
    // requested bytes; rounding both ends can allocate a two-page mapping
    // for a short record. The next single-page read can borrow its own pin.
    cache_start_ = offset;
  } else {
    const auto tail = (within + length) % page;
    if (tail != 0) {
      end += std::min<uint64_t>(page - tail, size_ - end);
    }
  }
  auto range = owner_->read(name_, cache_start_, end - cache_start_);
  if (!range) {
    return tl::make_unexpected(range.error());
  }
  cache_ = std::move(*range);
  return cache_.view().substr(static_cast<size_t>(offset - cache_start_),
                              length);
}

}  // namespace zvec::fts
