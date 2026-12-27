// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "utility/temporary_buffer_storage.h"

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

  enum class Order { kLabels, kKeys };

  // Include tables that will coexist with this allocation during dump.
  static bool keep_resident(size_t bytes, size_t file_bytes,
                            size_t pending_bytes, size_t dump_workspace);

  int init(size_t count, const std::string &prefix, Order order,
           size_t dump_workspace);
  int write(size_t index, const Record *records, size_t count);
  int read(size_t index, Record *records, size_t count) const;
  int sort();

 private:
  Order order_{Order::kKeys};
  size_t count_{0};
  size_t base_{0};
  ailego::BudgetedVector<Record> memory_;
  TemporaryBufferStorage::Pointer file_;
};

}  // namespace zvec::core
