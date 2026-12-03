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
#ifndef _WIN32
#include <cerrno>
#endif
#include <filesystem>
#include <utility>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/error_code.h"
#include "db/common/file_helper.h"
#include "db/common/typedef.h"

#define MAX_RECORD_SIZE 4194304  // 4Mb

namespace zvec {

std::atomic<uint64_t> LocalWalFile::total_sync_count_{0};

int LocalWalFile::append(std::string &&data) {
  WalRecord record;
  record.length_ = data.size();
  record.crc_ = ailego::Crc32c::Hash(
      reinterpret_cast<const void *>(data.data()), record.length_, 0);
  record.content_ = std::forward<std::string>(data);

  std::unique_lock lock(file_mutex_);
  CHECK_STATUS(read_only_, false);
  if (sync_failed_ || stopping_) {
    return -1;
  }
  if (write_record(record) < 0) {
    sync_failed_ = true;
    wakeup_.notify_all();
    WLOG_ERROR("Wal write record error. record.length_[%zu]",
               (size_t)record.length_);
    return -1;
  }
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

std::string LocalWalFile::next() {
  WalRecord record;
  if (read_record(record) > 0) {
    uint32_t tmp_crc = ailego::Crc32c::Hash(
        reinterpret_cast<const void *>(record.content_.data()), record.length_,
        0);
    if (tmp_crc == record.crc_) {
      return std::move(record.content_);
    } else {
      WLOG_ERROR(
          "Wal next error. record.length_[%zu] crc_[%zu] != tmp_crc[%zu]",
          (size_t)record.length_, (size_t)record.crc_, (size_t)tmp_crc);
    }
  }
  // end of file or read error
  return std::string();
}

int LocalWalFile::open(const WalOptions &wal_option) {
  CHECK_STATUS(opened_, false);
  if (wal_option.read_only && wal_option.create_new) {
    WLOG_ERROR("Cannot create a read-only WAL file");
    return -1;
  }
#ifndef _WIN32
  // Keep the original directory even if a relative WAL path later resolves
  // elsewhere. A reopened WAL may have survived a process exit before syncing.
  ailego::File directory;
  if (!wal_option.read_only) {
    const auto parent =
        ailego::FileHelper::PathFromUtf8(wal_path_).parent_path();
    if (!directory.open(parent.empty() ? "." : parent.c_str(), true)) {
      WLOG_ERROR("Cannot open WAL parent directory");
      return -1;
    }
  }
#endif
  if (wal_option.create_new) {
    if (FileHelper::FileExists(wal_path_)) {
      WLOG_ERROR("Wal open error. file already exist create_new[%d]",
                 wal_option.create_new);
      return -1;
    }

    if (!file_.create(wal_path_, false)) {
      WLOG_ERROR("Wal create error. create_new[%d]", wal_option.create_new);
      return -1;
    }

    // write wal header
    int write_size = file_.write((const void *)&header_, sizeof(header_));
    if (write_size != sizeof(header_)) {
      WLOG_ERROR("Wal write header error. create_new[%d]",
                 wal_option.create_new);
      return -1;
    }

  } else {
    if (!FileHelper::FileExists(wal_path_)) {
      WLOG_ERROR("Wal open error. file is not exist create_new[%d]",
                 wal_option.create_new);
      return -1;
    }

    if (!file_.open(wal_path_.c_str(), wal_option.read_only)) {
      WLOG_ERROR("Wal open error. create_new[%d]", wal_option.create_new);
      return -1;
    }

    // Appends start at the end; prepare_for_read() rewinds readers.
    file_.seek(0, ailego::File::Origin::End);
  }

#ifndef _WIN32
  parent_directory_ = std::move(directory);
#endif
  max_docs_wal_flush_ = wal_option.max_docs_wal_flush;
  read_only_ = wal_option.read_only;
  interval_ = std::chrono::milliseconds(wal_option.sync_interval_ms);
  appended_ = !wal_option.create_new && has_record() ? 1 : 0;
  synced_ = 0;
  stopping_ = false;
  removed_ = false;
  sync_failed_ = false;
  deadline_ = !read_only_ && interval_.count() && appended_
                  ? Clock::now() + interval_
                  : Clock::time_point::max();
  opened_ = true;
  if (!read_only_ && interval_.count()) {
    try {
      worker_ = std::thread(&LocalWalFile::sync_loop, this);
    } catch (const std::system_error &e) {
      WLOG_ERROR("Cannot start WAL sync worker: %s", e.what());
      close_file(wal_option.create_new);
      return -1;
    }
  }

  WLOG_INFO("Wal open success. create_new[%d]", wal_option.create_new);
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
    if ((remove_file && read_only_) || (!remove_file && !opened_) ||
        (opened_ && stopping_)) {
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
  if (opened_) {
    file_.close();
    parent_directory_.close();
    opened_ = false;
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
  CHECK_STATUS(opened_, true);
  const auto target = appended_;
  lock.unlock();
  return sync(target);
}

int LocalWalFile::sync(uint64_t target) {
  std::unique_lock lock(file_mutex_);
  wakeup_.wait(lock, [&] {
    return !syncing_ || synced_ >= target || sync_failed_ || stopping_;
  });
  if (sync_failed_ || read_only_ || (!opened_ && !removed_)) {
    return -1;
  }
  // A pinned, retired handle can still acknowledge a previously synced prefix.
  if (synced_ >= target) {
    return 0;
  }
  if (!opened_ || stopping_ || target > appended_) {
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
  const bool success = file_synced && directory_synced && !sync_failed_;
  if (success) {
    synced_ = before_sync;
    total_sync_count_.fetch_add(1, std::memory_order_relaxed);
  } else {
    sync_failed_ = true;
  }
  lock.unlock();
  wakeup_.notify_all();
  if (!success) {
    WLOG_ERROR("%s sync failed",
               directory_synced ? "WAL" : "WAL parent directory");
    return -1;
  }
  return 0;
}

void LocalWalFile::sync_loop() {
  std::unique_lock lock(file_mutex_);
  while (!stopping_ && !sync_failed_) {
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
  CHECK_STATUS(opened_, true);
  if (!file_.seek(0, ailego::File::Origin::Begin)) {
    return -1;
  }
  int read_size = file_.read((void *)&header_, sizeof(header_));
  if (read_size != sizeof(header_)) {
    WLOG_ERROR("Wal read header error.");
    return -1;
  }
  if (header_.wal_version != 0UL) {
    WLOG_ERROR("Wal version not support error.");
    return -1;
  }
  return 0;
}

//! Return 1 if success or -1 if write error
int LocalWalFile::write_record(WalRecord &record) {
  CHECK_STATUS(opened_, true);

  int write_size = 0;
  int ret = -1;

  do {
    write_size = file_.write((const void *)&record.length_, LENGTH_SIZE);
    if (write_size != LENGTH_SIZE) {
      WLOG_ERROR("Wal write error. record.length_ error write_size[%d]",
                 write_size);
      break;
    }

    write_size = file_.write((const void *)&record.crc_, CRC_SIZE);
    if (write_size != CRC_SIZE) {
      WLOG_ERROR("Wal write error. record.crc_ error write_size[%d]",
                 write_size);
      break;
    }

    write_size =
        file_.write((const void *)record.content_.data(), record.length_);
    if (write_size != (int)record.length_) {
      WLOG_ERROR("Wal write error. record.content_ error write_size[%d]",
                 write_size);
      break;
    }
    ret = 1;  // write one record success
  } while (false);

  return ret;
}

//! Return 1 if success or 0 if eof or -1 if read error
int LocalWalFile::read_record(WalRecord &record) {
  CHECK_STATUS(opened_, true);

  int read_size = 0;
  std::string err_msg;
  int ret = -1;

  do {
    read_size =
        file_.read(reinterpret_cast<void *>(&record.length_), LENGTH_SIZE);
    if (read_size == 0) {
      ret = 0;
      WLOG_INFO("Wal read finished. end of file");
      break;
    }

    if (read_size != LENGTH_SIZE) {
      WLOG_ERROR("Wal read error. record.length_ error read_size[%d]",
                 read_size);
      break;
    }

    read_size = file_.read(reinterpret_cast<void *>(&record.crc_), CRC_SIZE);
    if (read_size != CRC_SIZE) {
      WLOG_ERROR("Wal read error. record.crc_ error read_size[%d]", read_size);
      break;
    }

    // resize may crash if record.length_ very large
    if (record.length_ <= 0 || record.length_ > MAX_RECORD_SIZE) {
      WLOG_ERROR("Wal read error. record.length_ value error read_size[%d]",
                 read_size);
      break;
    }

    record.content_.resize(record.length_);
    read_size = file_.read((void *)const_cast<char *>(record.content_.data()),
                           record.length_);
    if (read_size != (int)record.length_) {
      WLOG_ERROR("Wal read error. record.content_ error read_size[%d]",
                 read_size);
      break;
    }
    ret = 1;  // read one record success
  } while (false);

  return ret;
}

};  // namespace zvec
