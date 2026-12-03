// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once


#include <cstdint>
#include <cstring>
#include <memory>
#include <roaring/roaring.h>
#include <zvec/db/status.h>
#include "db/common/constants.h"


namespace zvec {


class InvertedRangePostingReader {
 public:
  InvertedRangePostingReader() = default;


  ~InvertedRangePostingReader() {
    if (aligned_buffer_) {
      roaring_free(aligned_buffer_);
    }
  }


  InvertedRangePostingReader(const InvertedRangePostingReader &) = delete;
  InvertedRangePostingReader &operator=(const InvertedRangePostingReader &) =
      delete;


  roaring_bitmap_t *deserialize_portable(const char *data, size_t size,
                                         bool require_exact_size = false) {
    if (!data || size < sizeof(uint32_t)) {
      return nullptr;
    }
    uint32_t cookie;
    std::memcpy(&cookie, data, sizeof(cookie));
    // The portable run-container header includes a variable-size run bitmap.
    // The pinned CRoaring reader forms uint16_t pointers into the key table.
    const size_t keys_offset =
        (cookie & 0xffff) == 12347 ? 4 + ((cookie >> 16) + 8) / 8 : 8;
    if (keys_offset > size) {
      return nullptr;
    }
    if (reinterpret_cast<uintptr_t>(data + keys_offset) % alignof(uint16_t)) {
      if (size == SIZE_MAX) {
        return nullptr;
      }
      if (aligned_capacity_ < size + 1) {
        auto *buffer =
            static_cast<char *>(roaring_realloc(aligned_buffer_, size + 1));
        if (!buffer) {
          return nullptr;
        }
        aligned_buffer_ = buffer;
        aligned_capacity_ = size + 1;
      }
      char *copy = aligned_buffer_ + keys_offset % alignof(uint16_t);
      std::memcpy(copy, data, size);
      data = copy;
    }
    if (require_exact_size &&
        roaring_bitmap_portable_deserialize_size(data, size) != size) {
      return nullptr;
    }
    return roaring_bitmap_portable_deserialize_safe(data, size);
  }


  roaring_bitmap_t *deserialize(const char *data, size_t size) {
    if (!data || !size) {
      return nullptr;
    }
    const auto header = static_cast<unsigned char>(data[0]);
    if (!header) {
      return deserialize_portable(data + 1, size - 1);
    }
    if (!valid_docid_list(header, size)) {
      return nullptr;
    }

    auto *bitmap = roaring_bitmap_create();
    if (bitmap) {
      merge_docid_list(data, header, bitmap, false);
    }
    return bitmap;
  }


  Status merge(const char *data, size_t size, roaring_bitmap_t *bitmap,
               bool subtract) {
    if (!data || !size) {
      return Status::InvalidArgument();
    }
    const auto header = static_cast<unsigned char>(data[0]);
    if (header) {
      if (!valid_docid_list(header, size)) {
        return Status::InternalError();
      }
      merge_docid_list(data, header, bitmap, subtract);
      return Status::OK();
    }

    std::unique_ptr<roaring_bitmap_t, decltype(&roaring_bitmap_free)> posting(
        deserialize_portable(data + 1, size - 1), roaring_bitmap_free);
    if (!posting) {
      return Status::InternalError();
    }
    if (subtract) {
      roaring_bitmap_andnot_inplace(bitmap, posting.get());
    } else {
      roaring_bitmap_lazy_or_inplace(bitmap, posting.get(), true);
    }
    return Status::OK();
  }

 private:
  static bool valid_docid_list(unsigned char count, size_t size) {
    return count <= INVERT_ID_LIST_SIZE_THRESHOLD &&
           size == 1 + count * sizeof(uint32_t);
  }


  static void merge_docid_list(const char *data, unsigned char count,
                               roaring_bitmap_t *bitmap, bool subtract) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t doc_id;
      std::memcpy(&doc_id, data + 1 + i * sizeof(doc_id), sizeof(doc_id));
      if (subtract) {
        roaring_bitmap_remove(bitmap, doc_id);
      } else {
        roaring_bitmap_add(bitmap, doc_id);
      }
    }
  }

  char *aligned_buffer_{nullptr};
  size_t aligned_capacity_{0};
};


}  // namespace zvec
