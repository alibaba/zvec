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
#include <exception>
#include <limits>
#include <new>
#ifndef _WIN32
#include <sys/uio.h>
#include <cerrno>
#endif
#include <zvec/ailego/hash/crc32c.h>
#include "db/common/file_helper.h"
#include "db/common/typedef.h"

namespace zvec {
namespace {

// Version zero uses native byte order and checksums only the payload.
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

bool WriteRecord(ailego::File &file, RecordHeader header,
                 std::string_view payload) {
#ifndef _WIN32
  // Some platforms limit a single writev to INT_MAX bytes. Use File's
  // chunked writes for larger records and on Windows.
  if (payload.size() <= std::numeric_limits<int>::max() - sizeof(header)) {
    iovec parts[] = {{&header, sizeof(header)},
                     {const_cast<char *>(payload.data()), payload.size()}};
    ssize_t written;
    do {
      written = ::writev(file.native_handle(), parts, 2);
    } while (written < 0 && errno == EINTR);
    return written == static_cast<ssize_t>(sizeof(header) + payload.size());
  }
#endif
  return file.write(&header, sizeof(header)) == sizeof(header) &&
         file.write(payload.data(), payload.size()) == payload.size();
}

}  // namespace

int LocalWalFile::open(const WalOptions &options) {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (file_.is_valid() || (options.create_new && options.read_only)) return -1;

  if (options.create_new) {
    if (!file_.create_exclusive(wal_path_.c_str())) {
      WLOG_ERROR("Cannot create WAL");
      return -1;
    }
    const WalHeader header{};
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
  }
  read_only_ = options.read_only;
  max_docs_wal_flush_ = options.max_docs_wal_flush;
  docs_count_ = 0;
  return 0;
}

int LocalWalFile::close() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid()) return -1;
  file_.close();
  return 0;
}

int LocalWalFile::remove() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (read_only_) return -1;
  file_.close();
  if (FileHelper::FileExists(wal_path_) && !FileHelper::RemoveFile(wal_path_)) {
    WLOG_ERROR("Cannot remove WAL");
    return -1;
  }
  return 0;
}

bool LocalWalFile::has_record() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  return file_.is_valid() && file_size_ > sizeof(WalHeader);
}

int LocalWalFile::flush() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid() || read_only_ || state_ == State::FAILED) return -1;
  return sync_file();
}

int LocalWalFile::sync_file() {
  if (!file_.flush()) {
    WLOG_ERROR("Cannot flush WAL");
    state_ = State::FAILED;
    return -1;
  }
  docs_count_ = 0;
  return 0;
}

int LocalWalFile::append(std::string_view data) {
  if (data.empty() || data.size() > std::numeric_limits<uint32_t>::max()) {
    WLOG_ERROR("Invalid WAL payload length: %zu", data.size());
    return -1;
  }
  const RecordHeader header{static_cast<uint32_t>(data.size()),
                            ailego::Crc32c::Hash(data.data(), data.size(), 0)};

  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid() || read_only_ || state_ == State::FAILED) return -1;
  if (state_ != State::APPENDING && start_append() != 0) return -1;

  const auto max_offset =
      static_cast<size_t>(std::numeric_limits<ssize_t>::max());
  if (file_size_ > max_offset - sizeof(header) ||
      data.size() > max_offset - sizeof(header) - file_size_) {
    WLOG_ERROR("WAL exceeds the file offset range");
    return -1;
  }
  if (!WriteRecord(file_, header, data)) {
    // No later write may succeed behind a fragment of a failed record.
    WLOG_ERROR("Cannot append WAL record at offset %zu", file_size_);
    if (!file_.truncate(file_size_) ||
        !file_.seek(file_size_, ailego::File::Origin::Begin)) {
      state_ = State::FAILED;
    }
    return -1;
  }
  file_size_ += sizeof(header) + data.size();
  if (max_docs_wal_flush_ && ++docs_count_ == max_docs_wal_flush_) {
    return sync_file();
  }
  return 0;
}

int LocalWalFile::start_append() {
  // A direct reopen or an interrupted read may leave unread records. Check
  // them before deciding where it is safe to append. Segment recovery has
  // normally already consumed the entire WAL.
  if (state_ == State::UNCHECKED && start_read() != 0) return -1;
  while (read_offset_ < file_size_) {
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
  file_size_ = read_offset_;
  if (!file_.seek(file_size_, ailego::File::Origin::Begin)) {
    state_ = State::FAILED;
    return -1;
  }
  state_ = State::APPENDING;
  return 0;
}

int LocalWalFile::prepare_for_read() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid() || state_ == State::FAILED) return -1;
  return start_read();
}

int LocalWalFile::start_read() {
  WalHeader header;
  if (file_size_ < sizeof(header) ||
      file_size_ > static_cast<size_t>(std::numeric_limits<ssize_t>::max()) ||
      file_.read(0, &header, sizeof(header)) != sizeof(header) ||
      header.version != 0) {
    WLOG_ERROR("Invalid or unreadable WAL header");
    state_ = State::FAILED;
    return -1;
  }
  read_offset_ = sizeof(header);
  state_ = State::READING;
  return 0;
}

Result<std::optional<std::string>> LocalWalFile::next() {
  std::lock_guard<std::mutex> lock(file_mutex_);
  if (!file_.is_valid() || state_ != State::READING) {
    return tl::make_unexpected(
        Status::InternalError("WAL is not ready for reading"));
  }
  auto record = read_record();
  if (!record) state_ = State::FAILED;
  return record;
}

Result<std::optional<std::string>> LocalWalFile::read_record() {
  // A frame extending past the physical end is an interrupted append. A
  // short read inside the known extent is an I/O error. Leave read_offset_
  // on the last complete boundary until both the read and CRC succeed.
  const size_t remaining = file_size_ - read_offset_;
  RecordHeader header;
  if (remaining < sizeof(header)) return std::nullopt;
  if (file_.read(read_offset_, &header, sizeof(header)) != sizeof(header)) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot read the WAL record header at byte offset ", read_offset_,
        "."));
  }
  if (header.length == 0) {
    return tl::make_unexpected(Status::InternalError(
        "WAL record at byte offset ", read_offset_, " has zero length."));
  }
  if (header.length > remaining - sizeof(header)) return std::nullopt;

  std::string payload;
  try {
    payload.resize(header.length);
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "Insufficient memory to read the WAL record payload."));
  } catch (const std::exception &error) {
    return tl::make_unexpected(
        Status::InternalError("Cannot allocate ", header.length,
                              " bytes for the WAL record. ", error.what()));
  }
  if (file_.read(read_offset_ + sizeof(header), payload.data(),
                 payload.size()) != payload.size()) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot read ", header.length, " bytes of WAL payload at byte offset ",
        read_offset_ + sizeof(header), "."));
  }
  if (ailego::Crc32c::Hash(payload.data(), payload.size(), 0) != header.crc) {
    return tl::make_unexpected(Status::InternalError(
        "CRC mismatch for the WAL record at byte offset ", read_offset_, "."));
  }
  read_offset_ += sizeof(header) + payload.size();
  return std::optional<std::string>(std::move(payload));
}

}  // namespace zvec
