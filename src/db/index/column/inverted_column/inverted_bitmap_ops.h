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

#include <stddef.h>
#include <roaring/roaring.h>

#ifdef __cplusplus
extern "C" {
#endif

// Merge directly into matching, exclusively owned bitset containers. Source
// keys may be a subset of the destination; untouched containers are preserved.
// Returns zero without changing the destination when the general posting merge
// is needed.
int zvec_inverted_bitmap_try_merge_dense(roaring_bitmap_t *bitmap,
                                         const char *data, size_t size,
                                         int subtract, int lazy);

// Merge a bounded portable posting directly into a query-owned bitmap.
// Return 1 on success, 0 for a layout requiring the owning decoder, or -1 on
// allocation failure. On failure after a write the caller discards the bitmap.
int zvec_inverted_bitmap_try_or_bytes(roaring_bitmap_t *bitmap,
                                      const char *data, size_t length,
                                      int promote_arrays);
int zvec_inverted_bitmap_try_andnot_bytes(roaring_bitmap_t *bitmap,
                                          const char *data, size_t length);

typedef struct ZvecInvertedBitmapSubtract {
  uint64_t *array_words;
  size_t array_count;
  int active;
} zvec_inverted_bitmap_subtract;

// For a query-owned mixed bitmap, defer shrinking containers across matching
// portable postings. Initialize the scratch with zeroes and free array_words
// with roaring_aligned_free when discarding the query. A rejected posting
// does not change the batch. Finish before using the bitmap with Roaring.
int zvec_inverted_bitmap_defer_subtract(zvec_inverted_bitmap_subtract *scratch,
                                        roaring_bitmap_t *bitmap,
                                        const char *data, size_t size);

// Restore postings removed from the original prefix before finishing the
// batch. Restored values must belong to that prefix, including its arrays.
int zvec_inverted_bitmap_defer_restore(zvec_inverted_bitmap_subtract *scratch,
                                       roaring_bitmap_t *bitmap,
                                       const char *data, size_t size);

// Merge a short DocID list into an active batch, under the same restoration
// precondition as defer_restore. Rejects an unknown container key atomically.
int zvec_inverted_bitmap_defer_short(zvec_inverted_bitmap_subtract *scratch,
                                     roaring_bitmap_t *bitmap, const char *data,
                                     size_t size, int subtract);

// Restore the portable container invariants and release the scratch. If
// allocation fails, the bitmap is only safe to free.
int zvec_inverted_bitmap_finish_subtract(zvec_inverted_bitmap_subtract *scratch,
                                         roaring_bitmap_t *bitmap);

#ifdef __cplusplus
}
#endif
