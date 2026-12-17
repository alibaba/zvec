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
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <zvec/ailego/io/file.h>
#include "wal_file.h"

namespace zvec {

class LocalWalFile : public WalFile {
 public:
  explicit LocalWalFile(const std::string &wal_path) : wal_path_(wal_path) {}

  ~LocalWalFile() override {
    if (file_.is_valid()) {
      close();
    }
  }

  int append(std::string_view data) override;
  int prepare_for_read() override;
  Result<std::optional<std::string>> next() override;

  int open(const WalOptions &wal_option) override;
  int close() override;
  int flush() override;
  int remove() override;
  bool has_record() override;
  Status finish_replay() override;
  uint64_t size_bytes() const override {
    std::lock_guard lock(file_mutex_);
    return file_size_;
  }

  uint64_t last_sequence() const override {
    std::lock_guard lock(file_mutex_);
    return appended_;
  }
  int sync(uint64_t target) override;

  // Process-wide count of successful WAL syncs for tests and benchmarks only.
  static uint64_t TotalSyncCount() {
    return total_sync_count_.load(std::memory_order_relaxed);
  }

 protected:
  // The background worker can call this test hook. Subclasses that override it
  // must call close() in their destructor to join the worker before their
  // members are destroyed.
  virtual bool sync_file(ailego::File &file);

 private:
  // 1. UNCHECKED - An existing WAL is open but has not been validated.
  // 2. READING - The header is valid and next() reads from read_offset_.
  // 3. APPENDING - The cursor is at a valid record boundary at EOF.
  // 4. FAILED - Reopen the WAL before reading, appending or flushing again.
  enum class State { UNCHECKED, READING, APPENDING, FAILED };

  // The caller holds file_mutex_ for these operations.
  int start_read();
  Result<std::optional<std::string>> read_record();
  int start_append();

  void sync_loop();
  int close_file(bool remove_file);

  const std::string wal_path_;
  mutable std::mutex file_mutex_;
  ailego::File file_;
  // Held until the first POSIX sync or close.
  ailego::File parent_directory_;
  State state_{State::UNCHECKED};
  bool read_only_{false};
  uint64_t epoch_{0};
  bool frame_end_{false};
  bool truncated_tail_{false};
  uint32_t max_docs_wal_flush_{0};
  uint64_t appended_{0};
  uint64_t synced_{0};
  // Only sync failures block cleanup of an unreadable WAL.
  bool sync_failed_{false};
  std::chrono::milliseconds interval_{0};
  using Clock = std::chrono::steady_clock;
  Clock::time_point deadline_{Clock::time_point::max()};
  std::condition_variable wakeup_;
  static std::atomic<uint64_t> total_sync_count_;
  bool syncing_{false};
  bool removed_{false};
  std::thread worker_;
  bool stopping_{false};

  // Cached WAL size in bytes, including the file header and any incomplete
  // final record. Only this handle writes the file. In APPENDING, the file
  // cursor is at this offset, ready for the next write.
  size_t file_size_{0};

  // Byte offset of the next record to read. Each scan starts just after the
  // file header. We advance only after reading a complete record and verifying
  // its payload CRC.
  // If the final record is incomplete, this offset stays at its start so
  // start_append() can truncate the file here before writing again.
  size_t read_offset_{0};
};

}  // namespace zvec
