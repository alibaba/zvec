// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <arrow/api.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/db/doc.h>
#include "db/index/column/vector_column/vector_column_params.h"

namespace zvec::detail {

// Admit a batch before conversion, then transfer its reservation one row at a
// time. Keeping a single Doc must not keep the other rows charged. An aliasing
// shared_ptr also covers documents constructed by the direct Parquet reader.
class ReadDocBudget {
 public:
  explicit ReadDocBudget(bool buffered, bool wait_for_reclaim = true)
      : enabled_(buffered &&
                 ailego::MemoryLimitPool::get_instance().capacity()),
        wait_for_reclaim_(wait_for_reclaim) {}

  void reserve_rows(size_t count, size_t fields) {
    if (!enabled_) return;
    fields_ = fields;
    add_array(count, row_bytes(sizeof(Doc) + sizeof(Doc::Ptr)));
  }

  template <typename ArrowData>
  void reserve_payload(const ArrowData &data, bool wait_for_reclaim = true) {
    if (!enabled_) return;
    auto bytes = arrow::util::ReferencedBufferSize(data);
    if (!bytes.ok() || *bytes < 0 || static_cast<uint64_t>(*bytes) > SIZE_MAX)
      throw std::bad_alloc();
    reserve_bytes(static_cast<size_t>(*bytes), wait_for_reclaim);
  }

  void reserve_bytes(size_t bytes, bool wait_for_reclaim = true) {
    if (enabled_) add(memory_, bytes, wait_for_reclaim);
  }

  // The source buffer lives until conversion, the copy belongs to the Doc.
  ailego::MemoryReservation reserve_vector(
      const vector_column_params::VectorDataBuffer &buffer) {
    ailego::MemoryReservation scratch;
    if (!enabled_) return scratch;
    using namespace vector_column_params;
    if (auto *dense = std::get_if<DenseVectorBuffer>(&buffer.vector_buffer)) {
      add(scratch, dense->data.capacity());
      add(memory_, dense->data.size());
    } else {
      const auto &sparse = std::get<SparseVectorBuffer>(buffer.vector_buffer);
      add(scratch, sparse.indices.capacity());
      add(scratch, sparse.values.capacity());
      add(memory_, sparse.indices.size());
      add(memory_, sparse.values.size());
    }
    return scratch;
  }

  Doc::Ptr retain(Doc::Ptr doc) {
    if (!enabled_ || !doc) return doc;
    const size_t bytes = row_bytes(doc->memory_usage());
    return attach(std::move(doc), bytes);
  }

  // DocPtrMap is a public unordered_map. Give each value its own part of the
  // key/node allowance, including null entries for missing or deleted keys.
  void reserve_map(const std::vector<std::string> &keys) {
    if (!enabled_) return;
    add_array(keys.size(), kEntryBytes);
    size_t bytes = 0;
    for (const auto &key : keys) {
      if (key.size() > SIZE_MAX - bytes) throw std::bad_alloc();
      bytes += key.size();
    }
    add(memory_, bytes);
  }

  void retain_map(DocPtrMap &results) {
    if (!enabled_) return;
    for (auto &[key, doc] : results) {
      doc = attach(std::move(doc), kEntryBytes + key.size());
    }
  }

 private:
  struct Owner {
    ailego::MemoryReservation memory;
    Doc::Ptr doc;
  };
  static constexpr size_t kEntryBytes =
      sizeof(DocPtrMap::value_type) + sizeof(Owner) + 4 * sizeof(void *);

  void add(ailego::MemoryReservation &memory, size_t bytes,
           bool wait_for_reclaim = true) const {
    if (wait_for_reclaim_ && wait_for_reclaim)
      memory.add(bytes);
    else
      memory.add<false>(bytes);
  }

  void add_array(size_t count, size_t element_size) {
    if (wait_for_reclaim_)
      memory_.add_array(count, element_size);
    else
      memory_.add_array<false>(count, element_size);
  }

  size_t row_bytes(size_t payload) const {
    constexpr size_t field_bytes =
        sizeof(std::pair<const std::string, Doc::Value>) + 2 * sizeof(void *);
    if (payload > SIZE_MAX - sizeof(Owner) ||
        fields_ > (SIZE_MAX - sizeof(Owner) - payload) / field_bytes)
      throw std::bad_alloc();
    return sizeof(Owner) + payload + fields_ * field_bytes;
  }

  Doc::Ptr attach(Doc::Ptr doc, size_t bytes) {
    if (bytes > memory_.bytes()) add(memory_, bytes - memory_.bytes());
    auto *ptr = doc.get();
    auto owner =
        std::make_shared<Owner>(Owner{memory_.take(bytes), std::move(doc)});
    return Doc::Ptr(owner, ptr);
  }

  bool enabled_;
  bool wait_for_reclaim_;
  size_t fields_{0};
  ailego::MemoryReservation memory_;
};

}  // namespace zvec::detail
