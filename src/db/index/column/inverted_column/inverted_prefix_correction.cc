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

#include "inverted_prefix_correction.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <type_traits>
#include "db/common/constants.h"

// Match the C++ container declarations in the pinned CRoaring amalgamation.
namespace roaring::internal {
using container_t = api::container_s;

// NOLINTNEXTLINE(readability-identifier-naming)
struct array_container_s : public container_t {
  int32_t cardinality;
  int32_t capacity;
  uint16_t *array;
};

// NOLINTNEXTLINE(readability-identifier-naming)
struct bitset_container_s : public container_t {
  int32_t cardinality;
  uint64_t *words;
};

static_assert(std::is_empty_v<container_t>);
static_assert(std::is_standard_layout_v<array_container_s>);
static_assert(std::is_standard_layout_v<bitset_container_s>);
}  // namespace roaring::internal

using roaring::internal::array_container_s;
using roaring::internal::bitset_container_s;

extern "C" {
int bitset_container_compute_cardinality(const bitset_container_s *);

void bitset_container_free(bitset_container_s *);

array_container_s *array_container_create_given_capacity(int32_t);

void array_container_free(array_container_s *);

size_t bitset_extract_setbits_uint16(const uint64_t *, size_t, uint16_t *,
                                     uint16_t);
}

namespace zvec {

namespace {

constexpr size_t kBitsetWords = 1024;
constexpr uint8_t kBitsetContainer = 1;
constexpr uint8_t kArrayContainer = 2;
constexpr uint32_t kPortableCookie = 12346;
constexpr uint32_t kArrayCapacity = 4096;

template <typename T>
T read_number(const char *bytes) {
  T value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}


void update_word(uint64_t *words, uint16_t value, bool subtract) {
  const uint64_t mask = UINT64_C(1) << (value % 64);
  auto &word = words[value / 64];
  word = subtract ? word & ~mask : word | mask;
}


void merge_words(uint64_t *words, const char *bytes, bool subtract) {
  if (subtract) {
    for (size_t j = 0; j < kBitsetWords; ++j) {
      words[j] &= ~read_number<uint64_t>(bytes + j * sizeof(uint64_t));
    }
  } else {
    for (size_t j = 0; j < kBitsetWords; ++j) {
      words[j] |= read_number<uint64_t>(bytes + j * sizeof(uint64_t));
    }
  }
}
}  // namespace


InvertedPrefixCorrection::~InvertedPrefixCorrection() {
  if (array_words_) {
    roaring_aligned_free(array_words_);
  }
}


bool InvertedPrefixCorrection::merge(const char *data, size_t size,
                                     bool subtract) {
  if (!data || size == 0) {
    return false;
  }
  return data[0] == 0 ? merge_portable(data + 1, size - 1, subtract)
                      : merge_docids(data, size, subtract);
}


bool InvertedPrefixCorrection::merge_portable(const char *data, size_t size,
                                              bool subtract) {
  if (size < 8 || read_number<uint32_t>(data) != kPortableCookie) {
    return false;
  }
  roaring_array_t *array = &bitmap_->high_low_container;
  const uint32_t count = read_number<uint32_t>(data + 4);
  if (!count || count > static_cast<uint32_t>(array->size) ||
      (array->flags & (ROARING_FLAG_COW | ROARING_FLAG_FROZEN))) {
    return false;
  }

  const size_t payload_begin = 8 + static_cast<size_t>(count) * 8;
  if (payload_begin > size) {
    return false;
  }
  size_t position = payload_begin;
  size_t array_count = 0;
  if (!active_) {
    for (int32_t i = 0; i < array->size; ++i) {
      const uint8_t type = array->typecodes[i];
      if (type == kArrayContainer) {
        ++array_count;
      } else {
        if (type != kBitsetContainer) {
          return false;
        }
        auto *target =
            static_cast<const bitset_container_s *>(array->containers[i]);
        if (target->cardinality < 0) {
          return false;
        }
      }
    }
  }
  // TERM postings may cover only a subset of the prefix's container keys.
  // Validate the entire source before updating any destination or scratch.
  int32_t destination = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_number<uint16_t>(data + 8 + i * 4);
    while (destination < array->size && array->keys[destination] < key) {
      ++destination;
    }
    if (destination == array->size || array->keys[destination] != key) {
      return false;
    }
    ++destination;
    const uint32_t cardinality = read_number<uint16_t>(data + 10 + i * 4) + 1u;
    const size_t bytes = cardinality > kArrayCapacity
                             ? kBitsetWords * sizeof(uint64_t)
                             : cardinality * sizeof(uint16_t);
    if (bytes > size - position ||
        read_number<uint32_t>(data + 8 + count * 4 + i * 4) != position) {
      return false;
    }
    position += bytes;
  }
  // Bound scratch space while keeping sparse destinations in their original
  // representation until the entire subtraction batch has completed.
  if (position != size || array_count > kMaxArrayContainers) {
    return false;
  }

  if (array_count) {
    const size_t bytes = array_count * kBitsetWords * sizeof(uint64_t);
    array_words_ = static_cast<uint64_t *>(roaring_aligned_malloc(64, bytes));
    if (!array_words_) {
      return false;
    }
    std::memset(array_words_, 0, bytes);
    uint64_t *words = array_words_;
    for (int32_t i = 0; i < array->size; ++i) {
      if (array->typecodes[i] != kArrayContainer) {
        continue;
      }
      auto *source =
          static_cast<const array_container_s *>(array->containers[i]);
      for (int32_t j = 0; j < source->cardinality; ++j) {
        update_word(words, source->array[j], false);
      }
      words += kBitsetWords;
    }
  }

  // Keep the original sparse arrays until the end. Their scratch bitsets
  // avoid scanning the larger destination array for every small posting.
  size_t array_index = 0;
  destination = 0;
  position = payload_begin;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_number<uint16_t>(data + 8 + i * 4);
    while (array->keys[destination] < key) {
      array_index += array->typecodes[destination] == kArrayContainer;
      ++destination;
    }
    bitset_container_s array_mask{};
    bitset_container_s *target;
    if (array->typecodes[destination] == kArrayContainer) {
      array_mask.words = array_words_ + array_index * kBitsetWords;
      target = &array_mask;
    } else {
      target =
          static_cast<bitset_container_s *>(array->containers[destination]);
    }
    const uint32_t cardinality = read_number<uint16_t>(data + 10 + i * 4) + 1u;
    const char *payload = data + position;
    if (cardinality > kArrayCapacity) {
      merge_words(target->words, payload, subtract);
      position += kBitsetWords * sizeof(uint64_t);
    } else {
      for (uint32_t j = 0; j < cardinality; ++j) {
        update_word(target->words, read_number<uint16_t>(payload + j * 2),
                    subtract);
      }
      position += cardinality * 2;
    }
    target->cardinality = -1;
  }
  active_ = true;
  return true;
}


bool InvertedPrefixCorrection::merge_docids(const char *data, size_t size,
                                            bool subtract) {
  if (!active_) {
    return false;
  }
  const uint32_t count = static_cast<unsigned char>(data[0]);
  if (count > INVERT_ID_LIST_SIZE_THRESHOLD ||
      size != 1 + count * sizeof(uint32_t)) {
    return false;
  }
  roaring_array_t *array = &bitmap_->high_low_container;
  std::array<int32_t, INVERT_ID_LIST_SIZE_THRESHOLD> positions;
  const auto *keys = array->keys;
  const auto *end = keys + array->size;
  for (uint32_t i = 0; i < count; ++i) {
    const auto doc_id = read_number<uint32_t>(data + 1 + i * sizeof(uint32_t));
    const auto key = static_cast<uint16_t>(doc_id >> 16);
    const auto *match = std::lower_bound(keys, end, key);
    if (match == end || *match != key) {
      return false;
    }
    positions[i] = static_cast<int32_t>(match - keys);
  }
  for (uint32_t i = 0; i < count; ++i) {
    const int32_t position = positions[i];
    const auto doc_id = read_number<uint32_t>(data + 1 + i * sizeof(uint32_t));
    const auto value = static_cast<uint16_t>(doc_id);
    uint64_t *words;
    bitset_container_s *bits = nullptr;
    if (array->typecodes[position] == kArrayContainer) {
      size_t arrays_before = 0;
      for (int32_t j = 0; j < position; ++j) {
        arrays_before += array->typecodes[j] == kArrayContainer;
      }
      words = array_words_ + arrays_before * kBitsetWords;
    } else {
      bits = static_cast<bitset_container_s *>(array->containers[position]);
      words = bits->words;
    }
    update_word(words, value, subtract);
    if (bits) {
      bits->cardinality = -1;
    }
  }
  return true;
}


Status InvertedPrefixCorrection::finish() {
  if (!active_) {
    return Status::OK();
  }
  roaring_array_t *array = &bitmap_->high_low_container;
  const uint64_t *words = array_words_;
  for (int32_t i = 0; i < array->size; ++i) {
    if (array->typecodes[i] == kArrayContainer) {
      auto *target = static_cast<array_container_s *>(array->containers[i]);
      int32_t out = 0;
      for (int32_t j = 0; j < target->cardinality; ++j) {
        const uint16_t value = target->array[j];
        target->array[out] = value;
        out += (words[value / 64] >> (value % 64)) & 1;
      }
      target->cardinality = out;
      words += kBitsetWords;
    } else {
      auto *bits = static_cast<bitset_container_s *>(array->containers[i]);
      if (bits->cardinality < 0) {
        bits->cardinality = bitset_container_compute_cardinality(bits);
      }
      const int32_t cardinality = bits->cardinality;
      if (cardinality == 0 ||
          cardinality > static_cast<int32_t>(kArrayCapacity)) {
        continue;
      }
      array_container_s *target =
          array_container_create_given_capacity(cardinality);
      if (!target) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      "Failed to allocate prefix array container");
      }
      target->cardinality = static_cast<int32_t>(bitset_extract_setbits_uint16(
          bits->words, kBitsetWords, target->array, 0));
      bitset_container_free(bits);
      array->containers[i] = target;
      array->typecodes[i] = kArrayContainer;
    }
  }

  // Remove empty containers after all allocations succeed, so even a partly
  // normalized bitmap can be freed safely on allocation failure.
  int32_t out = 0;
  for (int32_t i = 0; i < array->size; ++i) {
    if (array->typecodes[i] == kArrayContainer) {
      auto *target = static_cast<array_container_s *>(array->containers[i]);
      if (!target->cardinality) {
        array_container_free(target);
        continue;
      }
    } else {
      auto *target = static_cast<bitset_container_s *>(array->containers[i]);
      if (!target->cardinality) {
        bitset_container_free(target);
        continue;
      }
    }
    array->containers[out] = array->containers[i];
    array->typecodes[out] = array->typecodes[i];
    array->keys[out] = array->keys[i];
    ++out;
  }
  array->size = out;
  if (array_words_) {
    roaring_aligned_free(array_words_);
  }
  array_words_ = nullptr;
  active_ = false;
  return Status::OK();
}


}  // namespace zvec
