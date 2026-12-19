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
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/utility/file_helper.h>
#include "fts_temp_directory.h"

namespace zvec::fts {
namespace {

constexpr size_t kMinSpoolCapacity = 64;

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
    const std::string &parent, uint64_t bytes, uint32_t files,
    size_t memory_bytes) {
  auto directory = FtsTempDirectory::Create(parent);
  if (!directory) {
    return tl::make_unexpected(directory.error());
  }
  return std::shared_ptr<FtsSpoolWorkspace>(
      new FtsSpoolWorkspace(std::move(*directory), bytes, files, memory_bytes));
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
  file_ = _wfopen(native.c_str(), create ? L"w+bxN" : L"r+bN");
#else
  int flags = O_RDWR | O_CLOEXEC;
  if (create) {
    flags |= O_CREAT | O_EXCL;
  }
  const int fd = ::open(native.c_str(), flags, 0600);
  if (fd >= 0) {
    file_ = ::fdopen(fd, create ? "w+b" : "r+b");
    if (!file_) {
      ::close(fd);
    }
  } else {
    file_ = nullptr;
  }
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
  if (size_ && std::fwrite(memory_.get(), 1, size_, file_) != size_) {
    return IoError();
  }
  workspace_->stats_.written_bytes += size_;
  position_ = size_;
  memory_.reset();
  workspace_->memory_left_ += capacity_;
  capacity_ = 0;
  return Status::OK();
}

FtsSpool::~FtsSpool() {
  workspace_->memory_left_ += capacity_;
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

bool FtsSpool::reserve_memory(uint64_t required) {
  if (required <= capacity_) {
    return true;
  }
  const size_t available = workspace_->memory_left_;
  if (required > available) {
    return false;
  }
  const size_t doubled = capacity_ <= available / 2 ? capacity_ * 2 : available;
  const size_t capacity =
      std::max(static_cast<size_t>(required),
               std::min(available, std::max(kMinSpoolCapacity, doubled)));
  std::unique_ptr<char[]> grown(new (std::nothrow) char[capacity]);
  if (!grown) {
    return false;
  }
  if (size_ > 0) {
    std::memcpy(grown.get(), memory_.get(), size_);
  }
  memory_ = std::move(grown);
  workspace_->memory_left_ = available - capacity + capacity_;
  capacity_ = capacity;
  return true;
}

size_t FtsSpool::reserve_reusable_prefix(size_t block_bytes, uint64_t blocks) {
  if (size_ || capacity_ || !block_bytes) {
    return 0;
  }
  const size_t allowance = workspace_->memory_left_ / 16;
  if (allowance < kMinSpoolCapacity) {
    return 0;
  }
  const size_t available_blocks = allowance / block_bytes;
  const size_t bytes =
      std::min<uint64_t>(available_blocks, blocks) * block_bytes;
  return bytes && reserve_memory(bytes) ? bytes : 0;
}

Status FtsSpool::append(std::string_view bytes) {
  if (!status_.ok()) {
    return status_;
  }
  if (bytes.empty()) {
    return Status::OK();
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
    if (reserve_memory(size_ + bytes.size())) {
      std::memcpy(memory_.get() + size_, bytes.data(), bytes.size());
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
    if (!bytes.empty()) {
      std::memcpy(memory_.get() + offset, bytes.data(), bytes.size());
    }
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
    return length ? std::string(memory_.get() + offset, length) : std::string{};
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
  if (status.ok()) {
    status = append_to(container);
  }
  return status.ok() ? container->end_section() : status;
}

Status FtsSpool::append_to(FtsContainerWriter *container) {
  if (!status_.ok()) {
    return status_;
  }
  if (memory_) {
    return container->append({memory_.get(), static_cast<size_t>(size_)});
  }
  Status status;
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
  return status;
}

Result<FtsSectionWindow::Layout> FtsSectionWindow::Resolve(
    FtsContainerReader::Pointer container, const std::string &section) {
  if (!container) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing FTS container"));
  }
  const auto *view = container->section_view(section);
  if (!view) {
    return tl::make_unexpected(
        Status::InternalError("Missing FTS section: ", section));
  }
  Layout layout;
  layout.section_ = view;
  layout.granule_ = container->buffer_pool_
                        ? ailego::kVectorPageSize
                        : container->metadata().layout_granule;
  layout.owner_ = std::move(container);
  return layout;
}

Result<std::unique_ptr<FtsSectionReader>> FtsSectionReader::Open(
    FtsContainerReader::Pointer container, const std::string &section) {
  auto layout = Resolve(std::move(container), section);
  if (!layout) {
    return tl::make_unexpected(layout.error());
  }
  return std::make_unique<FtsSectionReader>(std::move(*layout));
}

Result<std::string_view> FtsSectionWindow::refill(uint64_t offset,
                                                  size_t length) {
  if (!format::ValidRange(offset, length, size())) {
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
  full_mapped_ = false;
  // Buffer windows follow native backing-file pages, clipped to the
  // section. Mapped views need no page pins or cross-page copies and keep
  // their section-relative layout windows.
  const uint64_t page = granule_;
  uint64_t within =
      offset % page + (container_->buffer_pool_ ? section_->page_offset : 0);
  if (within >= page) {
    within -= page;
  }
  cache_start_ = offset - std::min(offset, within);
  uint64_t end = offset + length;
  if (container_->paged_queries() && length > page - within) {
    // A straddling record cannot borrow one native page. Request only its
    // bytes so the fallback needs no two-page mapping.
    cache_start_ = offset;
  } else {
    const auto tail = (within + length) % page;
    if (tail != 0) {
      end += std::min<uint64_t>(page - tail, size() - end);
    }
  }
  auto status = container_->refill_window(*section_, cache_start_,
                                          end - cache_start_, &cache_);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  return cache_.view().substr(static_cast<size_t>(offset - cache_start_),
                              length);
}

}  // namespace zvec::fts
