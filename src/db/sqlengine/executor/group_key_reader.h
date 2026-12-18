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
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/index/segment/forward_read_view.h"
#include "db/index/segment/segment.h"

namespace zvec::sqlengine {

// Reads a single scalar group-by key for a segment-local row ID during vector
// search. For sealed IPC segments it reads directly from ForwardColumn spans
// without acquiring segment locks or constructing single-row Arrow Tables.
//
// Owned by the query call frame; index callbacks capture only a weak_ptr so
// thread-local index contexts never pin mmap buffers or Segments after search.
class GroupKeyReader : public std::enable_shared_from_this<GroupKeyReader> {
 public:
  using Ptr = std::shared_ptr<GroupKeyReader>;

  static Ptr Create(const Segment::Ptr &segment, std::string field_name,
                    const FieldSchema *field_schema);

  std::string read(uint64_t row_id) const;

  std::function<std::string(uint64_t)> make_callback() const;

  bool uses_forward_column() const {
    return column_ != nullptr;
  }

  // Returns the first storage/decoding error recorded during read() callbacks.
  // Valid SQL NULL and valid empty string "" both map to "" per the
  // GroupResult API contract and never set an error.
  Status error() const {
    if (!has_error_.load(std::memory_order_acquire)) {
      return Status::OK();
    }
    std::lock_guard<std::mutex> lock(error_mtx_);
    return first_error_;
  }

 private:
  GroupKeyReader(ForwardColumn::Ptr column, std::weak_ptr<Segment> segment,
                 std::string field_name, const FieldSchema *field_schema)
      : column_(std::move(column)),
        weak_segment_(std::move(segment)),
        field_name_(std::move(field_name)),
        field_schema_(field_schema) {}

  void record_error(const Status &status) const;
  std::string read_from_column(uint64_t row_id) const;
  std::string read_from_segment(uint64_t row_id) const;

  ForwardColumn::Ptr column_;
  std::weak_ptr<Segment> weak_segment_;
  std::string field_name_;
  const FieldSchema *field_schema_{nullptr};

  mutable std::atomic<bool> has_error_{false};
  mutable std::mutex error_mtx_;
  mutable Status first_error_;
};

}  // namespace zvec::sqlengine
