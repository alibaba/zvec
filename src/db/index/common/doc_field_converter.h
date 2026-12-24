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

// Shared converters that fill Doc fields, used by SegmentImpl, DocIterator
// and the SQL engine so that field-type coverage and null semantics stay in
// one place.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <arrow/api.h>
#include <zvec/db/doc.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/common/arrow_chunk_span.h"
#include "db/index/column/vector_column/vector_column_params.h"

namespace zvec {

//! Extract elements `[offset, offset + length)` of a typed Arrow array into a
//! std::vector without allocating an intermediate Arrow Array slice. Shared by
//! list converters, BufferPoolForwardStore, and SegmentImpl::Fetch. zvec array
//! fields never store null elements, so no per-element null check is needed.
template <typename ArrowArrayT, typename T>
std::vector<T> ExtractTypedArraySlice(const ArrowArrayT *values, int64_t offset,
                                      int64_t length) {
  std::vector<T> vec;
  vec.reserve(static_cast<size_t>(length));
  const int64_t end = offset + length;
  for (int64_t i = offset; i < end; ++i) {
    if constexpr (std::is_same_v<ArrowArrayT, arrow::StringArray> ||
                  std::is_same_v<ArrowArrayT, arrow::BinaryArray>) {
      vec.emplace_back(values->GetView(i));
    } else {
      vec.emplace_back(values->Value(i));
    }
  }
  return vec;
}

//! Extract every element of a typed Arrow array into a std::vector.
template <typename ArrowArrayT, typename T>
std::vector<T> ExtractTypedArrayValues(const ArrowArrayT *values) {
  return ExtractTypedArraySlice<ArrowArrayT, T>(values, 0, values->length());
}

//! Set a Doc array field directly from row `row` of an Arrow ListArray without
//! allocating a sliced child Array. Caller guarantees `!list_array.IsNull(row)`
//! and that `list_array.values()` has dynamic type `ArrowArrayT`.
template <typename ArrowArrayT, typename T>
void SetListDocFieldFromRange(const arrow::ListArray &list_array, int64_t row,
                              const std::string &name, Doc *doc) {
  const auto *values =
      static_cast<const ArrowArrayT *>(list_array.values().get());
  doc->set(name, ExtractTypedArraySlice<ArrowArrayT, T>(
                     values, list_array.value_offset(row),
                     list_array.value_length(row)));
}

//! Convert a VectorDataBuffer (dense or sparse) fetched from a vector indexer
//! into the corresponding Doc vector field.
Status ConvertVectorDataBufferToDocField(
    const FieldSchema::Ptr &field,
    const vector_column_params::VectorDataBuffer &buf, Doc *doc);

//! Validating vector buffer converter for query output materialization:
//! leaves empty dense buffers / empty sparse indices unset (NULL), validates
//! element alignment and dimension/length consistency, and copies via memcpy.
Status ConvertVectorDataBufferToDocFieldChecked(
    const FieldSchema &field, const vector_column_params::VectorDataBuffer &buf,
    Doc *doc);

//! Convert every row of an Arrow array into the docs starting at `doc_it`
//! (one doc per row). Type dispatch and null checks happen once per column
//! (null rows leave the field unset). Covers every scalar and ARRAY_*
//! DataType.
Status ConvertArrowColumnToDocFields(const arrow::Array *array,
                                     const FieldSchema &field,
                                     DocPtrList::iterator doc_it);

//! Scatter-convert every row of an Arrow array into
//! `docs[0..array->length()-1]`, validating the Arrow array type once.
Status ConvertArrowColumnToDocPtrs(const arrow::Array *array,
                                   const FieldSchema &field, Doc *const *docs);

//! Convert selected row indices `rows[0..count-1]` of an Arrow array into
//! `docs[0..count-1]` without materializing an intermediate filtered Array.
Status ConvertArrowColumnRowsToDocPtrs(const arrow::Array *array,
                                       const FieldSchema &field,
                                       const uint32_t *rows, size_t count,
                                       Doc *const *docs);

//! Convert selected `(chunk_index, offset)` locations across `chunks` into
//! `docs[0..count-1]`, performing field-type dispatch once per column and
//! validating each visited chunk's type and row bounds.
Status ConvertArrowChunkRowsToDocPtrs(
    const std::vector<const arrow::Array *> &chunks, const FieldSchema &field,
    const ArrowChunkLocation *locs, size_t count, Doc *const *docs);

}  // namespace zvec
