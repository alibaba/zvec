// Copyright 2025-present the zvec project
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>
#include <string>
#include <ailego/utility/memory_helper.h>
#include <zvec/ailego/io/file.h>

namespace zvec::core {

class ChunkFileReader {
 public:
  struct Range {
    size_t offset, prefix, required, requested;
  };

  bool open(const std::string &path, bool direct) {
    if (!data_.open(path, true, direct)) {
      if (!direct || !data_.open(path, true, false)) return false;
      direct = false;
    }
    size_ = data_.size();
    alignment_ = direct ? ailego::MemoryHelper::PageSize() : 1;
    return true;
  }
  size_t size() const {
    return size_;
  }
  size_t alignment() const {
    return alignment_;
  }
  Range range(size_t offset, size_t bytes) const {
    const size_t prefix = offset % alignment_;
    const size_t required = prefix + bytes;
    return {offset - prefix, prefix, required,
            ailego_align(required, alignment_)};
  }
  size_t read(const Range &r, uint8_t *destination) {
    if (r.offset >= size_ || r.required > size_ - r.offset) return 0;
    return data_.read(static_cast<ssize_t>(r.offset), destination, r.requested);
  }

 private:
  ailego::File data_;
  size_t size_{0}, alignment_{1};
};

}  // namespace zvec::core
