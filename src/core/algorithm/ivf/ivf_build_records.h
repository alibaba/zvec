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

constexpr size_t kIVFBuildWindowBytes = 64UL << 10;

// A private byte stream of [key, vector] rows. After seal, readers share
// the file but never a cursor or an I/O buffer.
class IVFBuildSnapshot {
 public:
  struct ReadWindow {
    ailego::BudgetedMappedBuffer buffer;
    size_t begin{0};
    size_t end{0};
  };

  int init(const std::string &prefix, size_t size);
  int append(const void *data, size_t bytes);
  int seal();
  int read(size_t offset, size_t bytes, ReadWindow &window, const char **out,
           bool sequential) const;

 private:
  size_t padded(size_t bytes) const {
    return (bytes + block_ - 1) / block_ * block_;
  }

  std::unique_ptr<ailego::File> file_;
  ailego::BudgetedMappedBuffer writer_;
  size_t block_{1};  // Bytes. One means buffered I/O.
  size_t size_{0};
  size_t written_{0};
  size_t pending_{0};
  bool sealed_{false};
};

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

  static constexpr size_t kRunSize = kIVFBuildWindowBytes / sizeof(Record);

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
  // Exclusive key publication. The returned rows are valid until the next
  // refill or sort.
  int read_key_batch(size_t index, size_t *count, const Record **data,
                     ReadWindow &window);
  int sort();

 private:
  int read_batch(size_t index, size_t *count, const Record **data,
                 ReadWindow &window) const;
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
