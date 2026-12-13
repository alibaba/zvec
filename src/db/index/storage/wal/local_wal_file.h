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

#include <mutex>
#include <zvec/ailego/io/file.h>
#include "wal_file.h"

namespace zvec {

class LocalWalFile final : public WalFile {
 public:
  explicit LocalWalFile(const std::string &wal_path) : wal_path_(wal_path) {}

  int append(std::string_view data) override;
  int prepare_for_read() override;
  Result<std::optional<std::string>> next() override;

  int open(const WalOptions &wal_option) override;
  int close() override;
  int flush() override;
  int remove() override;
  bool has_record() override;

 private:
  // Reopened WALs must establish a valid record boundary before appending.
  enum class State { UNCHECKED, READING, APPENDING, FAILED };

  // The caller holds file_mutex_ for these operations.
  int start_read();
  Result<std::optional<std::string>> read_record();
  int start_append();
  int sync_file();

  const std::string wal_path_;
  std::mutex file_mutex_;
  ailego::File file_;
  State state_{State::UNCHECKED};
  bool read_only_{false};
  uint32_t max_docs_wal_flush_{0};
  uint32_t docs_count_{0};

  // Only this handle writes the active WAL. A read advances past complete
  // records only. In APPENDING the native cursor is at file_size_.
  size_t file_size_{0};
  size_t read_offset_{0};
};

}  // namespace zvec
