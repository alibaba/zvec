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


#include <cstddef>
#include <cstdint>
#include <roaring/roaring.h>
#include <zvec/db/status.h>


namespace zvec {


// Batches corrections on a query-owned prefix. Additions restore postings
// from an already removed bucket and must be subsets of the original prefix.
class InvertedPrefixCorrection {
 public:
  static constexpr size_t kMaxArrayContainers = 256;

  explicit InvertedPrefixCorrection(roaring_bitmap_t *bitmap)
      : bitmap_(bitmap) {}


  ~InvertedPrefixCorrection();


  InvertedPrefixCorrection(const InvertedPrefixCorrection &) = delete;
  InvertedPrefixCorrection &operator=(const InvertedPrefixCorrection &) =
      delete;


  // A false return leaves this posting unapplied. Finish prior corrections
  // before switching to ordinary Roaring operations.
  bool merge(const char *data, size_t size, bool subtract);


  Status finish();

 private:
  bool merge_portable(const char *data, size_t size, bool subtract);

  bool merge_docids(const char *data, size_t size, bool subtract);

  roaring_bitmap_t *bitmap_;
  uint64_t *array_words_{nullptr};
  bool active_{false};
};


}  // namespace zvec
