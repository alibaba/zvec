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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <zvec/db/status.h>


namespace zvec {

class WalFile;

using WalFilePtr = std::shared_ptr<WalFile>;

struct WalOptions {
  uint32_t max_docs_wal_flush{0};
  bool create_new{false};
  bool read_only{false};
};

class WalFile {
 public:
  //! Constructor
  WalFile() = default;

  //! Destructor
  virtual ~WalFile() = default;  // LCOV_EXCL_LINE

  //! Create an instance
  static WalFilePtr Create(const std::string &wal_path);

  //! Create an instance and open
  static int CreateAndOpen(const std::string &wal_path,
                           const WalOptions &wal_options, WalFilePtr *wal_file);

 public:
  // The caller owns the bytes. No reference is retained after append returns.
  virtual int append(std::string_view data) = 0;

  // Prepare before next(), including after an intervening append.
  virtual int prepare_for_read() = 0;

  // next() returns one of three results.
  // 1. Success with a string containing the CRC-verified payload.
  // 2. Success with std::nullopt at EOF or for an incomplete final record.
  // 3. An error status if the read fails or a record is corrupt.
  virtual Result<std::optional<std::string>> next() = 0;

 public:
  //! Open and initialize WalFile
  virtual int open(const WalOptions &wal_options) = 0;

  //! Close WalFile
  virtual int close() = 0;

  //! Remove wal disk file
  virtual int remove() = 0;

  //! Flush WalFile's memory to disk file
  virtual int flush() = 0;

  virtual bool has_record() = 0;
};

};  // namespace zvec
