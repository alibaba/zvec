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

#include "local_wal_file.h"
#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#ifndef _WIN32
#include <sys/uio.h>
#include <cerrno>
#endif
#include <filesystem>
#include <utility>
#include <zvec/ailego/hash/crc32c.h>
#include "db/common/file_helper.h"
#include "db/common/typedef.h"
#include "db/index/column/fts_column/fts_format.h"

namespace zvec {

std::atomic<uint64_t> LocalWalFile::total_sync_count_{0};

namespace {

constexpr size_t kEpochRecordLimit = WalOperation::kRecordLimit;
constexpr size_t kEpochFrameHeader = 12;
// Stored after the payload in version 2 epoch frames.
constexpr std::string_view kFrameEnd = "WEND";

// All valid epoch lengths have a nonzero high byte in their complement.
// A shorter persisted prefix may end in either the length or its complement.
bool IsTornLengthPrefix(std::string_view header, uint32_t length) {
  const auto last = header.find_last_not_of('\0');
  if (last == header.npos) {
    return true;
  }
  if (last >= 7 || length == 0 || length > kEpochRecordLimit) {
    return false;
  }
  for (size_t i = sizeof(length); i <= last; ++i) {
    if (static_cast<uint8_t>(header[i]) !=
        static_cast<uint8_t>(~length >> (8 * (i - sizeof(length))))) {
      return false;
    }
  }
  return true;
}

std::string EpochHeader(uint64_t epoch, bool frame_end) {
  std::string bytes(frame_end ? "ZVWALE02" : "ZVWALE01", 8);
  fts::format::AppendU64(epoch, &bytes);
  bytes.resize(32, '\0');
  fts::format::Sha256 hash;
  hash.update(bytes);
  const auto digest = hash.digest();
  bytes.append(reinterpret_cast<const char *>(digest.data()), digest.size());
  return bytes;
}

struct WalHeader {
  uint64_t version{0};
  uint64_t reserved[7]{};
};
static_assert(sizeof(WalHeader) == 64);

struct RecordHeader {
  uint32_t length;
  uint32_t crc;
};
static_assert(sizeof(RecordHeader) == 8);

bool WriteRecord(ailego::File &file, std::string_view header,
                 std::string_view payload, std::string_view trailer) {
  size_t written = 0;
#ifndef _WIN32
  // Some platforms reject writev requests larger than INT_MAX bytes.
  if (payload.size() <=
      std::numeric_limits<int>::max() - header.size() - trailer.size()) {
    iovec parts[] = {{const_cast<char *>(header.data()), header.size()},
                     {const_cast<char *>(payload.data()), payload.size()},
                     {const_cast<char *>(trailer.data()), trailer.size()}};
    ssize_t n;
    do {
      n = ::writev(file.native_handle(), parts, trailer.empty() ? 2 : 3);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) {
      return false;
    }
    written = static_cast<size_t>(n);
    if (written == header.size() + payload.size() + trailer.size()) {
      return true;
    }
  }
#endif
  // A short writev can stop inside any part of the frame. File::write
  // retries short writes and splits large transfers into chunks.
  for (auto part : {header, payload, trailer}) {
    if (written >= part.size()) {
      written -= part.size();
      continue;
    }
    part.remove_prefix(written);
    written = 0;
    if (file.write(part.data(), part.size()) != part.size()) {
      return false;
    }
  }
  return true;
}

}  // namespace

int LocalWalFile::open(const WalOptions &options) {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (file_.is_valid() || (options.create_new && options.read_only)) return -1;

#ifndef _WIN32
  // Keep the original directory even if a relative WAL path later resolves
  // elsewhere. A reopened WAL may have survived a process exit before syncing.
  ailego::File directory;
  if (!options.read_only) {
    const auto parent =
        ailego::FileHelper::PathFromUtf8(wal_path_).parent_path();
    if (!directory.open(parent.empty() ? "." : parent.c_str(), true)) {
      WLOG_ERROR("Cannot open WAL parent directory");
      return -1;
    }
  }
#endif
  epoch_ = options.epoch;
  frame_end_ = epoch_ != 0;
  truncated_tail_ = false;
  if (options.create_new) {
    if (!file_.create_exclusive(wal_path_.c_str())) {
      WLOG_ERROR("Cannot create WAL");
      return -1;
    }
    WalHeader header{};
    if (epoch_) {
      const auto bytes = EpochHeader(epoch_, frame_end_);
      std::memcpy(&header, bytes.data(), sizeof(header));
    }
    if (file_.write(&header, sizeof(header)) != sizeof(header)) {
      WLOG_ERROR("Cannot write WAL header");
      const auto identity = file_.identity();
      file_.close();
      ailego::File::DeleteIfSame(wal_path_, identity);
      return -1;
    }
    file_size_ = sizeof(header);
    state_ = State::APPENDING;
  } else {
    if (!file_.open(wal_path_, options.read_only)) {
      WLOG_ERROR("Cannot open WAL");
      return -1;
    }
    file_size_ = file_.size();
    state_ = State::UNCHECKED;
    if (epoch_ && start_read() != 0) {
      file_.close();
      return -1;
    }
  }
  read_only_ = options.read_only;
  max_docs_wal_flush_ = options.max_docs_wal_flush;
#ifndef _WIN32
  parent_directory_ = std::move(directory);
#endif
  interval_ = std::chrono::milliseconds(options.sync_interval_ms);
  // A newly created epoch must sync even an empty header before the
  // checkpoint may name it. It does not count as a user record.
  appended_ = ((epoch_ && options.create_new) || file_size_ > sizeof(WalHeader))
                  ? 1
                  : 0;
  synced_ = 0;
  stopping_ = false;
  removed_ = false;
  sync_failed_ = false;
  deadline_ = !read_only_ && interval_.count() && appended_ &&
                      state_ == State::APPENDING
                  ? Clock::now() + interval_
                  : Clock::time_point::max();
  if (!read_only_ && interval_.count()) {
    try {
      worker_ = std::thread(&LocalWalFile::sync_loop, this);
    } catch (const std::system_error &e) {
      WLOG_ERROR("Cannot start WAL sync worker: %s", e.what());
      const auto identity = file_.identity();
      file_.close();
      parent_directory_.close();
      if (options.create_new) {
        ailego::File::DeleteIfSame(wal_path_, identity);
      }
      return -1;
    }
  }
  return 0;
}

int LocalWalFile::close() {
  return close_file(false);
}

int LocalWalFile::remove() {
  return close_file(true);
}

int LocalWalFile::close_file(bool remove_file) {
  {
    std::lock_guard lock(file_mutex_);
    if (remove_file && removed_) {
      return 0;
    }
    if ((remove_file && read_only_) || (!remove_file && !file_.is_valid()) ||
        (file_.is_valid() && stopping_)) {
      return -1;
    }
    stopping_ = true;
    wakeup_.notify_all();
  }
  if (worker_.joinable()) {
    worker_.join();
  }
  std::unique_lock lock(file_mutex_);
  wakeup_.wait(lock, [this] { return !syncing_; });
  if (file_.is_valid()) {
    file_.close();
    parent_directory_.close();
    WLOG_INFO("Wal close success");
  }
  if (sync_failed_) {
    return -1;
  }
  if (remove_file) {
    if (!FileHelper::RemoveFile(wal_path_)) {
      std::error_code ec;
      const auto path = ailego::FileHelper::PathFromUtf8(wal_path_);
      if (std::filesystem::symlink_status(path, ec).type() !=
          std::filesystem::file_type::not_found) {
        WLOG_ERROR("Failed to remove WAL: %s", wal_path_.c_str());
        return -1;
      }
    }
    removed_ = true;
    WLOG_INFO("Wal remove success.");
  }
  return 0;
}

bool LocalWalFile::has_record() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  return file_.is_valid() && file_size_ > sizeof(WalHeader);
}

bool LocalWalFile::sync_file(ailego::File &file) {
#ifdef _WIN32
  return file.flush();
#else
  do {
    errno = 0;
    if (file.flush()) {
      return true;
    }
  } while (errno == EINTR);
  return false;
#endif
}

int LocalWalFile::flush() {
  std::unique_lock lock(file_mutex_);
  if (!file_.is_valid()) {
    return -1;
  }
  const auto target = appended_;
  lock.unlock();
  return sync(target);
}

int LocalWalFile::sync(uint64_t target) {
  std::unique_lock lock(file_mutex_);
  wakeup_.wait(lock, [&] {
    return !syncing_ || synced_ >= target || sync_failed_ || stopping_;
  });
  if (state_ == State::FAILED || read_only_ ||
      (!file_.is_valid() && !removed_)) {
    return -1;
  }
  // A pinned, retired handle can still acknowledge a previously synced prefix.
  if (synced_ >= target) {
    return 0;
  }
  if (!file_.is_valid() || stopping_ || target > appended_) {
    return -1;
  }
  const auto before_sync = appended_;
  syncing_ = true;
  // Appends during I/O start their own deadline. Only acknowledge this prefix.
  deadline_ = Clock::time_point::max();
  lock.unlock();
  const bool file_synced = sync_file(file_);
  bool directory_synced = true;
  if (file_synced && parent_directory_.is_valid()) {
    // A file fsync alone does not persist its entry in the directory.
    directory_synced = sync_file(parent_directory_);
    parent_directory_.close();
  }
  lock.lock();
  syncing_ = false;
  if (!file_synced || !directory_synced) {
    state_ = State::FAILED;
    sync_failed_ = true;
  }
  const bool success = state_ != State::FAILED;
  if (success) {
    synced_ = before_sync;
    total_sync_count_.fetch_add(1, std::memory_order_relaxed);
  }
  lock.unlock();
  wakeup_.notify_all();
  if (!file_synced || !directory_synced) {
    WLOG_ERROR("%s sync failed",
               directory_synced ? "WAL" : "WAL parent directory");
  }
  return success ? 0 : -1;
}

int LocalWalFile::append(std::string_view data) {
  if (data.empty() || data.size() > std::numeric_limits<uint32_t>::max()) {
    WLOG_ERROR("Invalid WAL payload length: %zu", data.size());
    return -1;
  }
  const RecordHeader header{static_cast<uint32_t>(data.size()),
                            ailego::Crc32c::Hash(data.data(), data.size(), 0)};

  std::unique_lock lock(file_mutex_);
  if (sync_failed_) {
    return kRejectedAfterSyncFailure;
  }
  if (!file_.is_valid() || read_only_ || stopping_ || state_ == State::FAILED) {
    return -1;
  }
  if (state_ != State::APPENDING) {
    wakeup_.wait(lock, [&] { return !syncing_; });
    if (sync_failed_) {
      return kRejectedAfterSyncFailure;
    }
    if (!file_.is_valid() || read_only_ || stopping_ ||
        state_ == State::FAILED) {
      return -1;
    }
    if (state_ != State::APPENDING && start_append() != 0) {
      return -1;
    }
  }

  std::string_view frame(reinterpret_cast<const char *>(&header),
                         sizeof(header));
  std::string epoch_header;
  if (epoch_) {
    if (data.size() > kEpochRecordLimit) {
      return -1;
    }
    fts::format::AppendU32(header.length, &epoch_header);
    fts::format::AppendU32(~header.length, &epoch_header);
    fts::format::AppendU32(header.crc, &epoch_header);
    frame = epoch_header;
  }
  const auto trailer = frame_end_ ? kFrameEnd : std::string_view{};
  if (!WriteRecord(file_, frame, data, trailer)) {
    // No later write may succeed behind a fragment of a failed record.
    WLOG_ERROR("Cannot append WAL record at offset %zu", file_size_);
    if (!file_.truncate(file_size_) ||
        !file_.seek(file_size_, ailego::File::Origin::Begin)) {
      WLOG_ERROR("Cannot roll back failed WAL append to byte offset %zu",
                 file_size_);
      state_ = State::FAILED;
    }
    if (epoch_) {
      // The caller must reopen to resolve the epoch's operation sequence.
      state_ = State::FAILED;
    }
    return -1;
  }
  file_size_ += frame.size() + data.size() + trailer.size();
  ++appended_;
  if (interval_.count() && deadline_ == Clock::time_point::max()) {
    deadline_ = Clock::now() + interval_;
    wakeup_.notify_all();
  }
  // A zero document threshold disables count-based sync.
  if (max_docs_wal_flush_ && appended_ - synced_ >= max_docs_wal_flush_) {
    const auto target = appended_;
    lock.unlock();
    return sync(target);
  }
  return 0;
}

int LocalWalFile::start_append() {
  if (state_ == State::UNCHECKED && start_read() != 0) return -1;
  while (!truncated_tail_ && read_offset_ < file_size_) {
    auto record = read_record();
    if (!record) {
      WLOG_ERROR("Cannot resume WAL append: %s", record.error().c_str());
      state_ = State::FAILED;
      return -1;
    }
    if (!*record) break;
  }
  if (read_offset_ < file_size_ && !file_.truncate(read_offset_)) {
    WLOG_ERROR("Cannot discard incomplete WAL tail");
    state_ = State::FAILED;
    return -1;
  }
  truncated_tail_ = false;
  file_size_ = read_offset_;
  if (!file_.seek(file_size_, ailego::File::Origin::Begin)) {
    WLOG_ERROR("Cannot seek to byte offset %zu to resume WAL append",
               file_size_);
    state_ = State::FAILED;
    return -1;
  }
  state_ = State::APPENDING;
  return 0;
}

Status LocalWalFile::finish_replay() {
  std::unique_lock lock(file_mutex_);
  wakeup_.wait(lock, [&] { return !syncing_; });
  if (read_only_ || stopping_ || state_ != State::READING ||
      (!truncated_tail_ && read_offset_ != file_size_)) {
    return Status::FailedPrecondition("Incomplete WAL replay");
  }
  const bool repair = truncated_tail_;
  if (start_append() != 0 || (repair && !sync_file(file_))) {
    state_ = State::FAILED;
    return Status::InternalError("Cannot repair truncated WAL tail");
  }
  if (interval_.count() && appended_ > synced_ &&
      deadline_ == Clock::time_point::max()) {
    deadline_ = Clock::now() + interval_;
    wakeup_.notify_all();
  }
  return Status::OK();
}

void LocalWalFile::sync_loop() {
  std::unique_lock lock(file_mutex_);
  while (!stopping_ && state_ != State::FAILED) {
    if (deadline_ == Clock::time_point::max()) {
      wakeup_.wait(lock);
    } else if (Clock::now() < deadline_) {
      const auto deadline = deadline_;
      wakeup_.wait_until(lock, deadline);
    } else {
      const auto target = appended_;
      lock.unlock();
      sync(target);
      lock.lock();
    }
  }
}

int LocalWalFile::prepare_for_read() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid() || stopping_ || state_ == State::FAILED) {
    return -1;
  }
  return start_read();
}

int LocalWalFile::start_read() {
  WalHeader header;
  if (file_size_ < sizeof(header) ||
      file_.read(0, &header, sizeof(header)) != sizeof(header) ||
      (!epoch_ && header.version != 0)) {
    WLOG_ERROR("Invalid or unreadable WAL header");
    state_ = State::FAILED;
    return -1;
  }
  if (epoch_) {
    const std::string_view bytes(reinterpret_cast<const char *>(&header),
                                 sizeof(header));
    frame_end_ = bytes.substr(0, 8) == "ZVWALE02";
    if (bytes != EpochHeader(epoch_, frame_end_)) {
      state_ = State::FAILED;
      return -1;
    }
  }
  truncated_tail_ = false;
  read_offset_ = sizeof(header);
  state_ = State::READING;
  return 0;
}

Result<std::optional<std::string>> LocalWalFile::next() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid() || stopping_ || state_ != State::READING) {
    return tl::make_unexpected(
        Status::InternalError("WAL is not ready for reading"));
  }
  auto record = read_record();
  if (!record) {
    state_ = State::FAILED;
  } else {
    truncated_tail_ = !*record && read_offset_ < file_size_;
  }
  return record;
}

Result<std::optional<std::string>> LocalWalFile::read_record() {
  const size_t remaining = file_size_ - read_offset_;
  // A persisted file size can cover several unwritten frames. A nonzero
  // byte after the damaged frame rules out a zero-filled crash tail.
  auto check_zero_tail =
      [&](size_t left,
          const char *error) -> Result<std::optional<std::string>> {
    char tail[4096];
    while (left) {
      const size_t count = std::min(left, sizeof(tail));
      if (file_.read(file_size_ - left, tail, count) != count) {
        return tl::make_unexpected(
            Status::InternalError("Short WAL tail read"));
      }
      if (std::string_view(tail, count).find_first_not_of('\0') !=
          std::string_view::npos) {
        return tl::make_unexpected(Status::InternalError(error));
      }
      left -= count;
    }
    return std::nullopt;
  };
  RecordHeader header;
  const size_t header_size = epoch_ ? kEpochFrameHeader : sizeof(header);
  if (remaining < header_size) {
    return std::nullopt;
  }
  char bytes[kEpochFrameHeader];
  if (file_.read(read_offset_, bytes, header_size) != header_size) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot read the WAL record header at byte offset ", read_offset_,
        "."));
  }
  if (epoch_) {
    fts::format::Decoder decoder(std::string_view(bytes, header_size));
    header.length = decoder.u32();
    const auto length = header.length;
    if (decoder.u32() != ~length) {
      if (IsTornLengthPrefix(std::string_view(bytes, header_size), length)) {
        return check_zero_tail(remaining - header_size,
                               "Invalid WAL frame length");
      }
      return tl::make_unexpected(
          Status::InternalError("Invalid WAL frame length"));
    }
    header.crc = decoder.u32();
    if (length > kEpochRecordLimit) {
      return tl::make_unexpected(
          Status::InternalError("Invalid WAL record length"));
    }
  } else {
    std::memcpy(&header, bytes, sizeof(header));
  }
  if (header.length == 0) {
    return tl::make_unexpected(Status::InternalError(
        "WAL record at byte offset ", read_offset_, " has zero length."));
  }
  const size_t body_size = header.length + (frame_end_ ? kFrameEnd.size() : 0);
  if (body_size > remaining - header_size) {
    return std::nullopt;
  }

  std::string payload;
  try {
    payload.resize(body_size);
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "Insufficient memory to read the WAL record payload."));
  } catch (const std::exception &error) {
    return tl::make_unexpected(
        Status::InternalError("Cannot allocate ", header.length,
                              " bytes for the WAL record. ", error.what()));
  }
  if (file_.read(read_offset_ + header_size, payload.data(), payload.size()) !=
      payload.size()) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot read ", header.length, " bytes of WAL payload at byte offset ",
        read_offset_ + header_size, "."));
  }
  if (frame_end_) {
    const auto end = std::string_view(payload).substr(header.length);
    if (end != kFrameEnd) {
      // The trailer completes the frame even when the payload's CRC matches.
      const auto zero = end.find('\0');
      if (zero == end.npos ||
          end.substr(0, zero) != kFrameEnd.substr(0, zero) ||
          end.find_first_not_of('\0', zero) != end.npos) {
        return tl::make_unexpected(
            Status::InternalError("Invalid WAL frame trailer"));
      }
      return check_zero_tail(remaining - header_size - body_size,
                             "Invalid WAL frame trailer");
    }
    payload.resize(header.length);
  }
  if (ailego::Crc32c::Hash(payload.data(), payload.size(), 0) != header.crc) {
    return tl::make_unexpected(Status::InternalError(
        "CRC mismatch for the WAL record at byte offset ", read_offset_, "."));
  }
  read_offset_ += header_size + body_size;
  return std::optional<std::string>(std::move(payload));
}


}  // namespace zvec
