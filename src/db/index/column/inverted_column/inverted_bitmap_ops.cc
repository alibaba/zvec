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

#include "inverted_bitmap_ops.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_MSC_VER)
#include <immintrin.h>
#define ZVEC_BITMAP_X86_TARGETS 1
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Match the C++ container declarations in the pinned CRoaring 2.0.4
// amalgamation. Its empty container base preserves the C layout.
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

// NOLINTNEXTLINE(readability-identifier-naming)
struct rle16_s {
  uint16_t value;
  uint16_t length;
};

// NOLINTNEXTLINE(readability-identifier-naming)
struct run_container_s : public container_t {
  int32_t n_runs;
  int32_t capacity;
  rle16_s *runs;
};

static_assert(std::is_empty_v<container_t>);
static_assert(std::is_standard_layout_v<array_container_s>);
static_assert(std::is_standard_layout_v<bitset_container_s>);
static_assert(std::is_standard_layout_v<run_container_s>);
}  // namespace roaring::internal

using roaring::internal::array_container_s;
using roaring::internal::bitset_container_s;
using roaring::internal::run_container_s;

enum { CONTAINER_BITSET = 1, CONTAINER_ARRAY = 2, CONTAINER_RUN = 3 };

// Container helpers exported by the pinned CRoaring implementation.
extern "C" {
bool extend_array(roaring_array_t *, int32_t);
void ra_insert_new_key_value_at(roaring_array_t *, int32_t, uint16_t,
                               roaring::api::container_s *, uint8_t);
void ra_remove_at_index_and_free(roaring_array_t *, int32_t);
bitset_container_s *bitset_container_create();
void run_container_free(run_container_s *);
int bitset_container_compute_cardinality(const bitset_container_s *);
void bitset_container_free(bitset_container_s *);
array_container_s *array_container_create_given_capacity(int32_t);
void array_container_free(array_container_s *);
size_t bitset_extract_setbits_uint16(const uint64_t *, size_t, uint16_t *,
                                    uint16_t);
}

static uint16_t read_u16(const char *data) {
  uint16_t value;
  memcpy(&value, data, sizeof(value));
  return value;
}

static uint32_t read_u32(const char *data) {
  uint32_t value;
  memcpy(&value, data, sizeof(value));
  return value;
}

#if defined(ZVEC_BITMAP_X86_TARGETS)
__attribute__((target("avx512f,avx512vpopcntdq"))) static int32_t
merge_bitset_avx512(uint64_t *words, const char *payload, int subtract,
                    int lazy) {
  if (lazy && !subtract) {
    for (size_t j = 0; j < 1024; j += 32) {
      const __m512i a = _mm512_loadu_si512(payload + j * sizeof(uint64_t));
      const __m512i b =
          _mm512_loadu_si512(payload + (j + 8) * sizeof(uint64_t));
      const __m512i c =
          _mm512_loadu_si512(payload + (j + 16) * sizeof(uint64_t));
      const __m512i d =
          _mm512_loadu_si512(payload + (j + 24) * sizeof(uint64_t));
      _mm512_storeu_si512(words + j,
                          _mm512_or_si512(a, _mm512_loadu_si512(words + j)));
      _mm512_storeu_si512(
          words + j + 8, _mm512_or_si512(b, _mm512_loadu_si512(words + j + 8)));
      _mm512_storeu_si512(
          words + j + 16,
          _mm512_or_si512(c, _mm512_loadu_si512(words + j + 16)));
      _mm512_storeu_si512(
          words + j + 24,
          _mm512_or_si512(d, _mm512_loadu_si512(words + j + 24)));
    }
    return -1;
  }
  __m512i count = _mm512_setzero_si512();
  for (size_t j = 0; j < 1024; j += 8) {
    const __m512i source = _mm512_loadu_si512(payload + j * sizeof(uint64_t));
    const __m512i target = _mm512_loadu_si512(words + j);
    const __m512i result = subtract ? _mm512_andnot_si512(source, target)
                                    : _mm512_or_si512(source, target);
    _mm512_storeu_si512(words + j, result);
    if (!lazy) count = _mm512_add_epi64(count, _mm512_popcnt_epi64(result));
  }
  return lazy ? -1 : (int32_t)_mm512_reduce_add_epi64(count);
}

__attribute__((target("avx2"))) static void merge_bitset_avx2(
    uint64_t *words, const char *payload, int subtract) {
  for (size_t j = 0; j < 1024; j += 4) {
    const __m256i source =
        _mm256_loadu_si256((const __m256i_u *)(payload + j * sizeof(uint64_t)));
    const __m256i target = _mm256_loadu_si256((const __m256i_u *)(words + j));
    const __m256i result = subtract ? _mm256_andnot_si256(source, target)
                                    : _mm256_or_si256(source, target);
    _mm256_storeu_si256((__m256i_u *)(words + j), result);
  }
}

// Adapted from CRoaring 2.0.4's Apache-licensed bitset_clear_list loop,
// Copyright 2016-2022 The CRoaring authors. Byte pointers avoid creating an
// unaligned uint16_t pointer; all loads are bounded by the preflight below.
static int32_t clear_array_x86(uint64_t *words, const char *list,
                               uint32_t length, int32_t cardinality) {
  uint64_t offset, load, pos;
  const uint64_t shift = 6;
  uint64_t card = (uint64_t)cardinality;
  const char *end = list + (size_t)length * 2;
  __asm__ volatile(
      "1:\n"
      "movzwq (%[list]), %[pos]\n"
      "shrx %[shift], %[pos], %[offset]\n"
      "mov (%[words],%[offset],8), %[load]\n"
      "btr %[pos], %[load]\n"
      "mov %[load], (%[words],%[offset],8)\n"
      "sbb $0, %[card]\n"
      "add $2, %[list]\n"
      "cmp %[list], %[end]\n"
      "jnz 1b"
      : [card] "+&r"(card), [list] "+&r"(list), [load] "=&r"(load),
        [pos] "=&r"(pos), [offset] "=&r"(offset)
      : [end] "r"(end), [words] "r"(words), [shift] "r"(shift)
      : "cc", "memory");
  return (int32_t)card;
}
#endif

// Keep the instruction dispatch inside the existing dense loop when this
// helper is also used by deferred subtraction.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline int32_t merge_bitset_bytes(bitset_container_s *target,
                                        const char *payload, int subtract,
                                        int lazy) {
#if defined(ZVEC_BITMAP_X86_TARGETS)
  if (__builtin_cpu_supports("avx512f") &&
      __builtin_cpu_supports("avx512vpopcntdq")) {
    return merge_bitset_avx512(target->words, payload, subtract, lazy);
  }
  if (__builtin_cpu_supports("avx2")) {
    merge_bitset_avx2(target->words, payload, subtract);
    return lazy ? -1 : bitset_container_compute_cardinality(target);
  }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
  uint16x8_t count = vdupq_n_u16(0);
  for (size_t j = 0; j < 8192; j += 16) {
    const uint8x16_t source = vld1q_u8((const uint8_t *)payload + j);
    const uint8x16_t before = vld1q_u8((const uint8_t *)target->words + j);
    const uint8x16_t after =
        subtract ? vbicq_u8(before, source) : vorrq_u8(before, source);
    vst1q_u8((uint8_t *)target->words + j, after);
    if (!lazy) count = vaddq_u16(count, vpaddlq_u8(vcntq_u8(after)));
  }
  return lazy ? -1 : (int32_t)vaddlvq_u16(count);
#else
  if (subtract) {
    for (size_t j = 0; j < 1024; ++j) {
      uint64_t word;
      memcpy(&word, payload + j * sizeof(word), sizeof(word));
      target->words[j] &= ~word;
    }
  } else {
    for (size_t j = 0; j < 1024; ++j) {
      uint64_t word;
      memcpy(&word, payload + j * sizeof(word), sizeof(word));
      target->words[j] |= word;
    }
  }
  return lazy ? -1 : bitset_container_compute_cardinality(target);
#endif
}

int zvec_inverted_bitmap_try_merge_dense(roaring_bitmap_t *bitmap,
                                         const char *data, size_t size,
                                         int subtract, int lazy) {
  if (!bitmap || !data || size < 8 || read_u32(data) != 12346) return 0;
  roaring_array_t *array = &bitmap->high_low_container;
  const uint32_t count = read_u32(data + 4);
  if (!count || count > 65536 || count > (uint32_t)array->size ||
      (array->flags & (ROARING_FLAG_COW | ROARING_FLAG_FROZEN))) {
    return 0;
  }
  size_t position = 8 + (size_t)count * 8;
  if (position > size) return 0;
  const int same_keys = count == (uint32_t)array->size;
  int32_t destination = 0;
  // Validate the entire source and destination before making any writes.
  // ANDNOT stays on this path only when every result remains a bitset; the
  // general reader handles shrinking, empty containers and shared storage.
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_u16(data + 8 + i * 4);
    if (same_keys)
      destination = (int32_t)i;
    else {
      while (destination < array->size && array->keys[destination] < key)
        ++destination;
    }
    if (destination == array->size ||
        array->typecodes[destination] != CONTAINER_BITSET ||
        array->keys[destination] != key) {
      return 0;
    }
    const uint32_t cardinality = read_u16(data + 8 + i * 4 + 2) + 1u;
    const size_t bytes = cardinality > 4096 ? 8192 : cardinality * 2;
    if (bytes > size - position) return 0;
    auto *target =
        static_cast<const bitset_container_s *>(array->containers[destination]);
    if ((subtract && target->cardinality <= (int32_t)cardinality + 4096) ||
        (!lazy && target->cardinality < 0)) {
      return 0;
    }
    position += bytes;
    if (!same_keys) ++destination;
  }

  position = 8 + (size_t)count * 8;
  destination = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (same_keys)
      destination = (int32_t)i;
    else {
      const uint16_t key = read_u16(data + 8 + i * 4);
      while (array->keys[destination] < key) ++destination;
    }
    const uint32_t cardinality = read_u16(data + 8 + i * 4 + 2) + 1u;
    auto *target =
        static_cast<bitset_container_s *>(array->containers[destination]);
    uint64_t *words = target->words;
    const char *payload = data + position;
    if (!subtract && target->cardinality == 65536) {
      position += cardinality > 4096 ? 8192 : cardinality * 2;
      continue;
    }
    if (cardinality > 4096) {
      target->cardinality =
          merge_bitset_bytes(target, payload, subtract, lazy && !subtract);
      position += 8192;
    } else {
      int32_t change = 0;
      if (subtract) {
#if defined(ZVEC_BITMAP_X86_TARGETS)
        if (__builtin_cpu_supports("bmi2")) {
          target->cardinality =
              clear_array_x86(words, payload, cardinality, target->cardinality);
        } else
#endif
        {
          for (uint32_t j = 0; j < cardinality; ++j) {
            const uint16_t value = read_u16(payload + j * 2);
            const uint64_t mask = UINT64_C(1) << (value % 64);
            const uint64_t before = words[value / 64];
            change += (before & mask) != 0;
            words[value / 64] = before & ~mask;
          }
          target->cardinality -= change;
        }
      } else if (lazy) {
        for (uint32_t j = 0; j < cardinality; ++j) {
          const uint16_t value = read_u16(payload + j * 2);
          words[value / 64] |= UINT64_C(1) << (value % 64);
        }
        target->cardinality = -1;
      } else {
        for (uint32_t j = 0; j < cardinality; ++j) {
          const uint16_t value = read_u16(payload + j * 2);
          const uint64_t mask = UINT64_C(1) << (value % 64);
          const uint64_t before = words[value / 64];
          change += (before & mask) == 0;
          words[value / 64] = before | mask;
        }
        target->cardinality += change;
      }
      position += cardinality * 2;
    }
  }
  return 1;
}

enum { BITSET_WORDS = 1024, MAX_BATCH_ARRAYS = 256 };

// Deferred corrections only need the bits. Count each changed destination
// once when normalizing the final result.
static inline void update_word(uint64_t *words, uint16_t value, int subtract) {
  const uint64_t mask = UINT64_C(1) << (value % 64);
  uint64_t *word = words + value / 64;
  *word = subtract ? *word & ~mask : *word | mask;
}

static int defer_merge(zvec_inverted_bitmap_subtract *scratch,
                       roaring_bitmap_t *bitmap, const char *data, size_t size,
                       int subtract) {
  if (!data || size < 8 || read_u32(data) != 12346) return 0;
  roaring_array_t *array = &bitmap->high_low_container;
  const uint32_t count = read_u32(data + 4);
  if (!count || count > (uint32_t)array->size ||
      (array->flags & (ROARING_FLAG_COW | ROARING_FLAG_FROZEN))) {
    return 0;
  }

  const size_t payload_begin = 8 + (size_t)count * 8;
  if (payload_begin > size) return 0;
  size_t position = payload_begin;
  size_t array_count = scratch->array_count;
  if (!scratch->active) {
    array_count = 0;
    for (int32_t i = 0; i < array->size; ++i) {
      const uint8_t type = array->typecodes[i];
      if (type == CONTAINER_ARRAY) {
        ++array_count;
      } else {
        if (type != CONTAINER_BITSET) return 0;
        auto *target =
            static_cast<const bitset_container_s *>(array->containers[i]);
        if (target->cardinality < 0) return 0;
      }
    }
  }
  // TERM postings may cover only a subset of the prefix's container keys.
  // Validate the entire source before updating any destination or scratch.
  int32_t destination = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_u16(data + 8 + i * 4);
    while (destination < array->size && array->keys[destination] < key)
      ++destination;
    if (destination == array->size || array->keys[destination] != key) return 0;
    ++destination;
    const uint32_t cardinality = read_u16(data + 10 + i * 4) + 1u;
    const size_t bytes = cardinality > 4096 ? 8192 : cardinality * 2;
    if (bytes > size - position) return 0;
    position += bytes;
  }
  // Bound scratch space while keeping sparse destinations in their original
  // representation until the entire subtraction batch has completed.
  if (array_count > MAX_BATCH_ARRAYS) {
    return 0;
  }

  if (array_count && !scratch->array_words) {
    const size_t bytes = array_count * BITSET_WORDS * sizeof(uint64_t);
    scratch->array_words =
        static_cast<uint64_t *>(roaring_aligned_malloc(64, bytes));
    if (!scratch->array_words) return 0;
    memset(scratch->array_words, 0, bytes);
    uint64_t *words = scratch->array_words;
    for (int32_t i = 0; i < array->size; ++i) {
      if (array->typecodes[i] != CONTAINER_ARRAY) continue;
      auto *source =
          static_cast<const array_container_s *>(array->containers[i]);
      for (int32_t j = 0; j < source->cardinality; ++j) {
        const uint16_t value = source->array[j];
        words[value / 64] |= UINT64_C(1) << (value % 64);
      }
      words += BITSET_WORDS;
    }
  }

  // Keep the original sparse arrays until the end. Their scratch bitsets
  // avoid scanning the larger destination array for every small posting.
  size_t array_index = 0;
  destination = 0;
  position = payload_begin;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_u16(data + 8 + i * 4);
    while (array->keys[destination] < key) {
      array_index += array->typecodes[destination] == CONTAINER_ARRAY;
      ++destination;
    }
    bitset_container_s array_mask{};
    bitset_container_s *target;
    if (array->typecodes[destination] == CONTAINER_ARRAY) {
      array_mask.words = scratch->array_words + array_index * BITSET_WORDS;
      target = &array_mask;
    } else {
      target =
          static_cast<bitset_container_s *>(array->containers[destination]);
    }
    const uint32_t cardinality = read_u16(data + 10 + i * 4) + 1u;
    const char *payload = data + position;
    if (cardinality > 4096) {
      (void)merge_bitset_bytes(target, payload, subtract, 1);
      position += 8192;
    } else {
      for (uint32_t j = 0; j < cardinality; ++j) {
        update_word(target->words, read_u16(payload + j * 2), subtract);
      }
      position += cardinality * 2;
    }
    target->cardinality = -1;
  }
  scratch->array_count = array_count;
  scratch->active = 1;
  return 1;
}

int zvec_inverted_bitmap_defer_subtract(zvec_inverted_bitmap_subtract *scratch,
                                        roaring_bitmap_t *bitmap,
                                        const char *data, size_t size) {
  return defer_merge(scratch, bitmap, data, size, 1);
}

int zvec_inverted_bitmap_defer_restore(zvec_inverted_bitmap_subtract *scratch,
                                       roaring_bitmap_t *bitmap,
                                       const char *data, size_t size) {
  return defer_merge(scratch, bitmap, data, size, 0);
}

int zvec_inverted_bitmap_defer_short(zvec_inverted_bitmap_subtract *scratch,
                                     roaring_bitmap_t *bitmap, const char *data,
                                     size_t size, int subtract) {
  if (!scratch->active || !data || !size) return 0;
  const uint32_t count = (unsigned char)data[0];
  if (!count || size != 1 + count * sizeof(uint32_t)) return 0;
  roaring_array_t *array = &bitmap->high_low_container;
  int32_t positions[255];
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = (uint16_t)(read_u32(data + 1 + i * 4) >> 16);
    int32_t begin = 0, end = array->size;
    while (begin < end) {
      const int32_t middle = begin + (end - begin) / 2;
      if (array->keys[middle] < key)
        begin = middle + 1;
      else
        end = middle;
    }
    if (begin == array->size || array->keys[begin] != key) return 0;
    positions[i] = begin;
  }
  for (uint32_t i = 0; i < count; ++i) {
    const int32_t position = positions[i];
    const uint16_t value = (uint16_t)read_u32(data + 1 + i * 4);
    uint64_t *words;
    bitset_container_s *bits = NULL;
    if (array->typecodes[position] == CONTAINER_ARRAY) {
      size_t arrays_before = 0;
      for (int32_t j = 0; j < position; ++j)
        arrays_before += array->typecodes[j] == CONTAINER_ARRAY;
      words = scratch->array_words + arrays_before * BITSET_WORDS;
    } else {
      bits = static_cast<bitset_container_s *>(array->containers[position]);
      words = bits->words;
    }
    update_word(words, value, subtract);
    if (bits) bits->cardinality = -1;
  }
  return 1;
}

int zvec_inverted_bitmap_finish_subtract(zvec_inverted_bitmap_subtract *scratch,
                                         roaring_bitmap_t *bitmap) {
  if (!scratch->active) return 1;
  roaring_array_t *array = &bitmap->high_low_container;
  const uint64_t *words = scratch->array_words;
  for (int32_t i = 0; i < array->size; ++i) {
    if (array->typecodes[i] == CONTAINER_ARRAY) {
      auto *target =
          static_cast<array_container_s *>(array->containers[i]);
      int32_t out = 0;
      for (int32_t j = 0; j < target->cardinality; ++j) {
        const uint16_t value = target->array[j];
        target->array[out] = value;
        out += (words[value / 64] >> (value % 64)) & 1;
      }
      target->cardinality = out;
      words += BITSET_WORDS;
    } else {
      auto *bits =
          static_cast<bitset_container_s *>(array->containers[i]);
      if (bits->cardinality < 0) {
        bits->cardinality = bitset_container_compute_cardinality(bits);
      }
      const int32_t cardinality = bits->cardinality;
      if (cardinality == 0 || cardinality > 4096) continue;
      array_container_s *target =
          array_container_create_given_capacity(cardinality);
      if (!target) return 0;
      target->cardinality = (int32_t)bitset_extract_setbits_uint16(
          bits->words, BITSET_WORDS, target->array, 0);
      bitset_container_free(bits);
      array->containers[i] = target;
      array->typecodes[i] = CONTAINER_ARRAY;
    }
  }

  // Remove empty containers after all allocations succeed, so even a partly
  // normalized bitmap can be freed safely on allocation failure.
  int32_t out = 0;
  for (int32_t i = 0; i < array->size; ++i) {
    if (array->typecodes[i] == CONTAINER_ARRAY) {
      auto *target =
          static_cast<array_container_s *>(array->containers[i]);
      if (!target->cardinality) {
        array_container_free(target);
        continue;
      }
    } else {
      auto *target =
          static_cast<bitset_container_s *>(array->containers[i]);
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
  roaring_aligned_free(scratch->array_words);
  scratch->array_words = NULL;
  scratch->array_count = 0;
  scratch->active = 0;
  return 1;
}

typedef struct PortablePosting {
  const char *headers;
  uint32_t count;
  size_t payload_offset;
} PortablePosting;

// Validate bounds and destination types before changing the destination.
// Run-encoded source postings use the general owning decoder.
static bool prepare_portable_posting(const roaring_array_t *array,
                                     const char *data, size_t length,
                                     bool subtract, PortablePosting *posting,
                                     int32_t *missing) {
  if (length < 8 || read_u32(data) != 12346 ||
      (array->flags & (ROARING_FLAG_COW | ROARING_FLAG_FROZEN))) {
    return false;
  }
  const uint32_t count = read_u32(data + 4);
  if (!count || count > 65536) return false;
  const size_t begin = 8 + (size_t)count * 8;
  if (begin > length) return false;

  const char *headers = data + 8;
  size_t offset = begin;
  int32_t pos = 0;
  uint16_t prior = 0;
  *missing = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_u16(headers + i * 4);
    if (i && key <= prior) return false;
    prior = key;
    const uint32_t cardinality = (uint32_t)read_u16(headers + i * 4 + 2) + 1;
    const size_t bytes =
        cardinality > 4096 ? 8192 : cardinality * sizeof(uint16_t);
    if (bytes > length - offset) return false;
    offset += bytes;
    while (pos < array->size && array->keys[pos] < key) ++pos;
    if (pos == array->size || array->keys[pos] != key) {
      ++*missing;
      continue;
    }
    const uint8_t type = array->typecodes[pos];
    if (type != CONTAINER_ARRAY && type != CONTAINER_BITSET &&
        !(subtract && type == CONTAINER_RUN)) {
      return false;
    }
    if (subtract && type == CONTAINER_BITSET &&
        static_cast<const bitset_container_s *>(array->containers[pos])
                ->cardinality < 0) {
      return false;
    }
    ++pos;
  }
  posting->headers = headers;
  posting->count = count;
  posting->payload_offset = begin;
  return true;
}

static void set_serialized_array(uint64_t *words, const char *values,
                                 uint32_t count) {
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t v = read_u16(values + i * sizeof(v));
    words[v / 64] |= UINT64_C(1) << (v % 64);
  }
}

// The first array is naturally aligned. The second is serialized bytes.
// Keep the current heads in registers and copy the unconsumed tail.
static size_t union_array_bytes(const uint16_t *left, size_t left_size,
                                const char *right, size_t right_size,
                                uint16_t *out) {
  const uint16_t *left_end = left + left_size;
  const char *right_end = right + right_size * sizeof(uint16_t);
  uint16_t *write = out;
  uint16_t a = *left, b = read_u16(right);
  while (true) {
    if (a < b) {
      *write++ = a;
      if (++left == left_end) break;
      a = *left;
    } else if (a > b) {
      *write++ = b;
      right += sizeof(uint16_t);
      if (right == right_end) break;
      b = read_u16(right);
    } else {
      *write++ = a;
      ++left;
      right += sizeof(uint16_t);
      if (left == left_end || right == right_end) break;
      a = *left;
      b = read_u16(right);
    }
  }
  if (left != left_end) {
    const size_t remaining = (size_t)(left_end - left);
    memmove(write, left, remaining * sizeof(uint16_t));
    write += remaining;
  } else if (right != right_end) {
    const size_t bytes = (size_t)(right_end - right);
    memcpy(write, right, bytes);
    write += bytes / sizeof(uint16_t);
  }
  return (size_t)(write - out);
}

static int union_serialized_array(array_container_s *target,
                                  const char *values, uint32_t count) {
  const int32_t old_count = target->cardinality;
  const int32_t total = old_count + (int32_t)count;
  const bool grow = target->capacity < total;
  uint16_t *out = target->array;
  uint16_t *left = out;
  if (grow) {
    out = static_cast<uint16_t *>(
        roaring_malloc((size_t)(2 * total) * sizeof(uint16_t)));
    if (!out) return 0;
  } else {
    memmove(out + count, out, (size_t)old_count * sizeof(uint16_t));
    left = out + count;
  }

  const size_t cardinality =
      union_array_bytes(left, (size_t)old_count, values, count, out);
  if (grow) {
    roaring_free(target->array);
    target->array = out;
    target->capacity = 2 * total;
  }
  target->cardinality = (int32_t)cardinality;
  return 1;
}

// 1: success, 0: unsupported layout (unchanged), -1: allocation error.
// The caller discards its query-local result on allocation errors.
int zvec_inverted_bitmap_try_or_bytes(roaring_bitmap_t *bitmap,
                                      const char *data, size_t length,
                                      int promote_arrays) {
  roaring_array_t *array = &bitmap->high_low_container;
  PortablePosting posting;
  int32_t missing;
  if (!prepare_portable_posting(array, data, length, false, &posting, &missing))
    return 0;
  if (missing && !extend_array(array, missing)) return -1;

  const char *headers = posting.headers;
  const uint32_t count = posting.count;
  size_t offset = posting.payload_offset;
  int32_t pos = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_u16(headers + i * 4);
    const uint32_t n = (uint32_t)read_u16(headers + i * 4 + 2) + 1;
    const int incoming_bitset = n > 4096;
    const char *bytes = data + offset;
    offset += incoming_bitset ? 8192 : n * sizeof(uint16_t);
    while (pos < array->size && array->keys[pos] < key) ++pos;
    if (pos == array->size || array->keys[pos] != key) {
      if (incoming_bitset) {
        bitset_container_s *target = bitset_container_create();
        if (!target) return -1;
        memcpy(target->words, bytes, 8192);
        target->cardinality = (int32_t)n;
        ra_insert_new_key_value_at(array, pos, key, target, CONTAINER_BITSET);
      } else {
        array_container_s *target =
            array_container_create_given_capacity((int32_t)n);
        if (!target) return -1;
        memcpy(target->array, bytes, n * sizeof(uint16_t));
        target->cardinality = (int32_t)n;
        ra_insert_new_key_value_at(array, pos, key, target, CONTAINER_ARRAY);
      }
    } else if (array->typecodes[pos] == CONTAINER_BITSET) {
      auto *target =
          static_cast<bitset_container_s *>(array->containers[pos]);
      if (target->cardinality != 65536) {
        if (incoming_bitset) {
          target->cardinality = merge_bitset_bytes(target, bytes, 0, 1);
        } else {
          set_serialized_array(target->words, bytes, n);
          target->cardinality = -1;
        }
      }
    } else {
      auto *target =
          static_cast<array_container_s *>(array->containers[pos]);
      if (incoming_bitset || promote_arrays ||
          target->cardinality + (int32_t)n > 1024) {
        bitset_container_s *bitset = bitset_container_create();
        if (!bitset) return -1;
        if (incoming_bitset)
          memcpy(bitset->words, bytes, 8192);
        else
          set_serialized_array(bitset->words, bytes, n);
        for (int32_t j = 0; j < target->cardinality; ++j) {
          const uint16_t v = target->array[j];
          bitset->words[v / 64] |= UINT64_C(1) << (v % 64);
        }
        bitset->cardinality = -1;
        array_container_free(target);
        array->containers[pos] = bitset;
        array->typecodes[pos] = CONTAINER_BITSET;
      } else if (!union_serialized_array(target, bytes, n)) {
        return -1;
      }
    }
    ++pos;
  }
  return 1;
}

static int32_t andnot_sparse_bitset(bitset_container_s *target,
                                    const char *values, uint32_t count) {
#if defined(ZVEC_BITMAP_X86_TARGETS)
  if (__builtin_cpu_supports("bmi2"))
    return clear_array_x86(target->words, values, count, target->cardinality);
#endif
  int32_t remaining = target->cardinality;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t value = read_u16(values + i * sizeof(value));
    const uint64_t mask = UINT64_C(1) << (value % 64);
    uint64_t *word = target->words + value / 64;
    remaining -= (*word & mask) != 0;
    *word &= ~mask;
  }
  return remaining;
}

static void andnot_sparse_array(array_container_s *target,
                                const char *values, uint32_t count) {
  uint16_t *array = target->array;
  int32_t read = 0, write = 0;
  uint32_t pos = 0;
  uint16_t source = read_u16(values);
  while (read < target->cardinality) {
    const uint16_t value = array[read];
    if (value < source) {
      array[write++] = value;
      ++read;
    } else if (value == source) {
      ++read;
      if (++pos == count) break;
      source = read_u16(values + pos * sizeof(source));
    } else {
      if (++pos == count) break;
      source = read_u16(values + pos * sizeof(source));
    }
  }
  const int32_t left = target->cardinality - read;
  if (left && write != read) {
    memmove(array + write, array + read, (size_t)left * sizeof(uint16_t));
  }
  target->cardinality = write + left;
}

static void andnot_dense_array(array_container_s *target,
                               const char *source) {
  int32_t write = 0;
  for (int32_t i = 0; i < target->cardinality; ++i) {
    const uint16_t value = target->array[i];
    uint64_t word;
    memcpy(&word, source + (value / 64) * sizeof(word), sizeof(word));
    target->array[write] = value;
    write += 1 - ((word >> (value % 64)) & 1);
  }
  target->cardinality = write;
}

static bitset_container_s *subtract_from_run(
    const run_container_s *run, const char *source, uint32_t count) {
  if (count > 4096 && run->n_runs == 1) {
    const uint32_t begin = run->runs[0].value;
    const uint32_t end = begin + run->runs[0].length + 1;
    const uint32_t first = begin / 64, last = (end - 1) / 64;
    bitset_container_s *result = bitset_container_create();
    if (!result) return NULL;
    for (uint32_t i = first; i <= last; ++i) {
      uint64_t next;
      memcpy(&next, source + i * sizeof(next), sizeof(next));
      result->words[i] = ~next;
    }
    result->words[first] &= UINT64_MAX << (begin % 64);
    result->words[last] &= UINT64_MAX >> ((64 - end % 64) % 64);
    result->cardinality = bitset_container_compute_cardinality(result);
    return result;
  }
  bitset_container_s *result = bitset_container_create();
  if (!result) return NULL;
  for (int32_t i = 0; i < run->n_runs; ++i) {
    const uint32_t begin = run->runs[i].value;
    const uint32_t end = begin + run->runs[i].length + 1;
    const uint32_t first = begin / 64, last = (end - 1) / 64;
    const uint64_t low = UINT64_MAX << (begin % 64);
    const uint64_t high = UINT64_MAX >> ((64 - end % 64) % 64);
    if (first == last) {
      result->words[first] |= low & high;
    } else {
      result->words[first] |= low;
      for (uint32_t j = first + 1; j < last; ++j) result->words[j] = UINT64_MAX;
      result->words[last] |= high;
    }
    result->cardinality += end - begin;
  }
  result->cardinality = count > 4096
                            ? merge_bitset_bytes(result, source, 1, 0)
                            : andnot_sparse_bitset(result, source, count);
  return result;
}

// 1 succeeds, 0 leaves the destination untouched, -1 reports allocation
// failure. All pointers derived from the portable source are byte pointers.
int zvec_inverted_bitmap_try_andnot_bytes(roaring_bitmap_t *bitmap,
                                          const char *data, size_t length) {
  roaring_array_t *array = &bitmap->high_low_container;
  PortablePosting posting;
  int32_t missing;
  if (!prepare_portable_posting(array, data, length, true, &posting, &missing))
    return 0;

  const char *headers = posting.headers;
  const uint32_t count = posting.count;
  size_t offset = posting.payload_offset;
  int32_t pos = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t key = read_u16(headers + i * 4);
    const uint32_t n = (uint32_t)read_u16(headers + i * 4 + 2) + 1;
    const int dense = n > 4096;
    const char *source = data + offset;
    offset += dense ? 8192 : n * sizeof(uint16_t);
    while (pos < array->size && array->keys[pos] < key) ++pos;
    if (pos == array->size) break;
    if (array->keys[pos] != key) continue;

    int32_t remaining;
    const uint8_t type = array->typecodes[pos];
    if (type == CONTAINER_ARRAY) {
      auto *target =
          static_cast<array_container_s *>(array->containers[pos]);
      if (dense)
        andnot_dense_array(target, source);
      else
        andnot_sparse_array(target, source, n);
      remaining = target->cardinality;
    } else {
      bitset_container_s *target;
      if (type == CONTAINER_RUN) {
        auto *run =
            static_cast<run_container_s *>(array->containers[pos]);
        target = subtract_from_run(run, source, n);
        if (!target) return -1;
        run_container_free(run);
        array->containers[pos] = target;
        array->typecodes[pos] = CONTAINER_BITSET;
        remaining = target->cardinality;
      } else {
        target = static_cast<bitset_container_s *>(array->containers[pos]);
        remaining = dense ? merge_bitset_bytes(target, source, 1, 0)
                          : andnot_sparse_bitset(target, source, n);
        target->cardinality = remaining;
      }
      if (remaining > 0 && remaining <= 4096) {
        array_container_s *sparse =
            array_container_create_given_capacity(remaining);
        if (!sparse) return -1;
        sparse->cardinality = (int32_t)bitset_extract_setbits_uint16(
            target->words, 1024, sparse->array, 0);
        bitset_container_free(target);
        array->containers[pos] = sparse;
        array->typecodes[pos] = CONTAINER_ARRAY;
      }
    }
    if (!remaining) {
      ra_remove_at_index_and_free(array, pos);
    } else {
      ++pos;
    }
  }
  return 1;
}
