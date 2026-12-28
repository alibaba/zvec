// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/io/file.h>

namespace zvec::core {

// Both assignment and key lookup order rows by (key, ordinal). A build owns
// one scratch file per ordering. The second half holds alternate merge runs.
class IVFBuildRecords {
 public:
  struct Record {
    uint64_t key;
    uint32_t id;
    uint32_t reserved{0};

    bool operator<(const Record &rhs) const {
      return key != rhs.key ? key < rhs.key : id < rhs.id;
    }
  };

  static constexpr size_t kRunSize = (64UL << 10) / sizeof(Record);

  int init(size_t count, const std::string &prefix);
  bool spilled() const {
    return file_ != nullptr;
  }
  int write(size_t index, const Record *records, size_t count);
  int read(size_t index, Record *records, size_t count) const;
  int sort();

 private:
  int write_file(size_t offset, const Record *records, size_t count);

  size_t count_{0};
  size_t base_{0};
  ailego::BudgetedVector<Record> memory_;
  std::unique_ptr<ailego::File> file_;
};

}  // namespace zvec::core
