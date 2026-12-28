// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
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

  bool direct_io() const {
    return block_ > 1;
  }

  // One window per traversal of a single, immutable run. Iterators on
  // different centroids may read concurrently.
  struct ReadWindow {
    ailego::BudgetedMappedBuffer buffer;
    size_t begin{0};
    size_t end{0};
    bool read_ahead{true};
  };

  // Drop only optional storage. A partial direct block remains pending.
  int release_write_window(bool *released);
  bool release_read_ahead(ReadWindow &window) const;

  // Spilled records are appended in ordinal order before sorting.
  int write(size_t index, const Record *records, size_t count);
  int read(size_t index, Record *records, size_t count,
           ReadWindow *window = nullptr) const;
  // Expose the contiguous part of a spilled run, valid until the next refill.
  int read_batch(size_t index, size_t *count, const Record **data,
                 ReadWindow &window) const;
  int sort();

 private:
  int begin_write();
  int write_file(size_t offset, const Record *records, size_t count);
  int write_run(size_t offset, Record *records, size_t count);
  int read_run(size_t offset, Record *records, size_t count) const;
  size_t padded(size_t count) const {
    return (count + block_ - 1) / block_ * block_;
  }

  size_t count_{0};
  size_t base_{0};
  size_t block_{1};  // In records. One means buffered I/O.
  size_t appended_{0};
  size_t pending_{0};
  bool minimal_windows_{false};
  ailego::BudgetedMappedBuffer minimum_;
  ailego::BudgetedMappedBuffer write_window_;
  ailego::BudgetedVector<Record> memory_;
  std::unique_ptr<ailego::File> file_;
};

}  // namespace zvec::core
