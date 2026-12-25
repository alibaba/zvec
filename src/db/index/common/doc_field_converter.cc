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

#include "doc_field_converter.h"
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace zvec {

namespace {

enum class VectorConvertPolicy { kLegacy, kChecked };

template <typename T, VectorConvertPolicy Policy>
Status ConvertDenseVector(const FieldSchema &field,
                          const vector_column_params::DenseVectorBuffer &buffer,
                          size_t expected_elements, Doc *doc) {
  size_t elem_count = 0;
  if constexpr (Policy == VectorConvertPolicy::kChecked) {
    if (buffer.data.empty()) {
      return Status::OK();
    }
    if (buffer.data.size() % sizeof(T) != 0 ||
        buffer.data.size() / sizeof(T) != expected_elements) {
      return Status::InvalidArgument(
          "Vector dimension not match [", field.name(),
          "]: expected dimension=", expected_elements,
          " vs actual bytes=", buffer.data.size());
    }
    elem_count = expected_elements;
  } else {
    elem_count = buffer.data.size() / sizeof(T);
  }
  std::vector<T> vector_data(elem_count);
  if (elem_count > 0) {
    std::memcpy(vector_data.data(), buffer.data.data(), elem_count * sizeof(T));
  }
  doc->set(field.name(), std::move(vector_data));
  return Status::OK();
}

template <typename ValueType, VectorConvertPolicy Policy>
Status ConvertSparseVector(
    const FieldSchema &field,
    const vector_column_params::SparseVectorBuffer &buffer, Doc *doc) {
  size_t indices_count = 0;
  size_t values_count = 0;
  if constexpr (Policy == VectorConvertPolicy::kChecked) {
    if (buffer.indices.empty()) {
      return Status::OK();
    }
    if (buffer.indices.size() % sizeof(uint32_t) != 0 ||
        buffer.values.size() % sizeof(ValueType) != 0) {
      return Status::InvalidArgument("Sparse vector buffer size not aligned [",
                                     field.name(),
                                     "]: indices bytes=", buffer.indices.size(),
                                     " values bytes=", buffer.values.size());
    }
    indices_count = buffer.indices.size() / sizeof(uint32_t);
    values_count = buffer.values.size() / sizeof(ValueType);
    if (indices_count != values_count) {
      return Status::InvalidArgument(
          "Sparse vector indices and values size mismatch [", field.name(),
          "]: indices count=", indices_count,
          " vs values count=", values_count);
    }
  } else {
    indices_count = buffer.indices.size() / sizeof(uint32_t);
    values_count = buffer.values.size() / sizeof(ValueType);
  }

  std::vector<uint32_t> indices_vector(indices_count);
  if (indices_count > 0) {
    std::memcpy(indices_vector.data(), buffer.indices.data(),
                indices_count * sizeof(uint32_t));
  }
  std::vector<ValueType> values_vector(values_count);
  if (values_count > 0) {
    std::memcpy(values_vector.data(), buffer.values.data(),
                values_count * sizeof(ValueType));
  }
  doc->set(field.name(),
           std::make_pair(std::move(indices_vector), std::move(values_vector)));
  return Status::OK();
}

template <VectorConvertPolicy Policy>
Status ConvertVectorDataBufferImpl(
    const FieldSchema &field, const vector_column_params::VectorDataBuffer &buf,
    Doc *doc) {
  if (std::holds_alternative<vector_column_params::DenseVectorBuffer>(
          buf.vector_buffer)) {
    const auto &dense =
        std::get<vector_column_params::DenseVectorBuffer>(buf.vector_buffer);
    const size_t dim = static_cast<size_t>(field.dimension());
    switch (field.data_type()) {
      case DataType::VECTOR_BINARY32:
        return ConvertDenseVector<uint32_t, Policy>(
            field, dense, dim / sizeof(uint32_t), doc);
      case DataType::VECTOR_BINARY64:
        return ConvertDenseVector<uint64_t, Policy>(
            field, dense, dim / sizeof(uint64_t), doc);
      case DataType::VECTOR_FP16:
        return ConvertDenseVector<float16_t, Policy>(field, dense, dim, doc);
      case DataType::VECTOR_FP32:
        return ConvertDenseVector<float, Policy>(field, dense, dim, doc);
      case DataType::VECTOR_FP64:
        return ConvertDenseVector<double, Policy>(field, dense, dim, doc);
      case DataType::VECTOR_INT8:
        return ConvertDenseVector<int8_t, Policy>(field, dense, dim, doc);
      case DataType::VECTOR_INT16:
        return ConvertDenseVector<int16_t, Policy>(field, dense, dim, doc);
      default:
        return Status::InvalidArgument(
            "Unsupported dense vector element type: ", field.data_type());
    }
  }
  if (std::holds_alternative<vector_column_params::SparseVectorBuffer>(
          buf.vector_buffer)) {
    const auto &sparse =
        std::get<vector_column_params::SparseVectorBuffer>(buf.vector_buffer);
    switch (field.data_type()) {
      case DataType::SPARSE_VECTOR_FP16:
        return ConvertSparseVector<float16_t, Policy>(field, sparse, doc);
      case DataType::SPARSE_VECTOR_FP32:
        return ConvertSparseVector<float, Policy>(field, sparse, doc);
      default:
        return Status::InvalidArgument(
            "Unsupported sparse vector element type: ", field.data_type());
    }
  }
  return Status::InvalidArgument("Unsupported vector buffer type");
}

//! Set the value at `row` of a typed Arrow array into a Doc field. The row
//! must be valid (non-null); callers dispatch by field type, which guarantees
//! the array's dynamic type.
template <typename ArrowArrayT>
void SetScalarValue(const ArrowArrayT *typed_array, int64_t row,
                    const std::string &name, Doc *doc) {
  if constexpr (std::is_same_v<ArrowArrayT, arrow::StringArray> ||
                std::is_same_v<ArrowArrayT, arrow::BinaryArray>) {
    doc->set(name, std::string(typed_array->GetView(row)));
  } else {
    doc->set(name, typed_array->Value(row));
  }
}

//! Unified row-level scalar setter: checks null_count() once, so all-valid
//! arrays are filled without per-row null checks.
template <typename ArrayT, typename RowAt, typename DocAt>
Status SetScalarRows(const ArrayT &array, const std::string &name, size_t count,
                     RowAt row_at, DocAt doc_at) {
  const bool no_null = array.null_count() == 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t row = row_at(i);
    if (no_null || !array.IsNull(row)) {
      SetScalarValue(&array, row, name, doc_at(i));
    }
  }
  return Status::OK();
}

//! Unified row-level list setter. null_count() refers to row-level nulls
//! (whole list null for a row); list elements never store nulls in zvec.
template <typename ElementArrayT, typename T, typename RowAt, typename DocAt>
Status SetListRows(const arrow::ListArray &list_array, const std::string &name,
                   size_t count, RowAt row_at, DocAt doc_at) {
  const bool no_null = list_array.null_count() == 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t row = row_at(i);
    if (no_null || !list_array.IsNull(row)) {
      SetListDocFieldFromRange<ElementArrayT, T>(list_array, row, name,
                                                 doc_at(i));
    }
  }
  return Status::OK();
}

template <typename ArrowArrayT, arrow::Type::type ArrowTypeId, bool IsList,
          typename ElementT = void>
struct ArrowFieldMapping {
  using ArrayType = ArrowArrayT;
  using ValueType = ElementT;
  static constexpr arrow::Type::type kArrowTypeId = ArrowTypeId;
  static constexpr bool kIsList = IsList;
};

template <typename Mapping>
Status ValidateArrowArrayType(const arrow::Array &array,
                              const FieldSchema &field) {
  auto type = array.type();
  if (!type) {
    return Status::InternalError("Arrow array has null type for field: ",
                                 field.name());
  }
  if constexpr (Mapping::kIsList) {
    if (type->id() != arrow::Type::LIST) {
      return Status::InternalError("Arrow list type mismatch for field: ",
                                   field.name(), " actual=", type->ToString());
    }
    const auto &list_type = static_cast<const arrow::ListType &>(*type);
    if (!list_type.value_type() ||
        list_type.value_type()->id() != Mapping::kArrowTypeId) {
      return Status::InternalError(
          "Arrow list element type mismatch for field: ", field.name(),
          " actual=", type->ToString());
    }
  } else {
    if (type->id() != Mapping::kArrowTypeId) {
      return Status::InternalError("Arrow type mismatch for field: ",
                                   field.name(), " actual=", type->ToString());
    }
  }
  return Status::OK();
}

template <typename Fn>
Status DispatchArrowFieldType(const FieldSchema &field, Fn &&fn) {
  switch (field.data_type()) {
    case DataType::BINARY:
      return fn(
          ArrowFieldMapping<arrow::BinaryArray, arrow::Type::BINARY, false>{});
    case DataType::STRING:
      return fn(
          ArrowFieldMapping<arrow::StringArray, arrow::Type::STRING, false>{});
    case DataType::BOOL:
      return fn(
          ArrowFieldMapping<arrow::BooleanArray, arrow::Type::BOOL, false>{});
    case DataType::INT32:
      return fn(
          ArrowFieldMapping<arrow::Int32Array, arrow::Type::INT32, false>{});
    case DataType::INT64:
      return fn(
          ArrowFieldMapping<arrow::Int64Array, arrow::Type::INT64, false>{});
    case DataType::UINT32:
      return fn(
          ArrowFieldMapping<arrow::UInt32Array, arrow::Type::UINT32, false>{});
    case DataType::UINT64:
      return fn(
          ArrowFieldMapping<arrow::UInt64Array, arrow::Type::UINT64, false>{});
    case DataType::FLOAT:
      return fn(
          ArrowFieldMapping<arrow::FloatArray, arrow::Type::FLOAT, false>{});
    case DataType::DOUBLE:
      return fn(
          ArrowFieldMapping<arrow::DoubleArray, arrow::Type::DOUBLE, false>{});
    case DataType::ARRAY_BINARY:
      return fn(ArrowFieldMapping<arrow::BinaryArray, arrow::Type::BINARY, true,
                                  std::string>{});
    case DataType::ARRAY_STRING:
      return fn(ArrowFieldMapping<arrow::StringArray, arrow::Type::STRING, true,
                                  std::string>{});
    case DataType::ARRAY_BOOL:
      return fn(ArrowFieldMapping<arrow::BooleanArray, arrow::Type::BOOL, true,
                                  bool>{});
    case DataType::ARRAY_INT32:
      return fn(ArrowFieldMapping<arrow::Int32Array, arrow::Type::INT32, true,
                                  int32_t>{});
    case DataType::ARRAY_INT64:
      return fn(ArrowFieldMapping<arrow::Int64Array, arrow::Type::INT64, true,
                                  int64_t>{});
    case DataType::ARRAY_UINT32:
      return fn(ArrowFieldMapping<arrow::UInt32Array, arrow::Type::UINT32, true,
                                  uint32_t>{});
    case DataType::ARRAY_UINT64:
      return fn(ArrowFieldMapping<arrow::UInt64Array, arrow::Type::UINT64, true,
                                  uint64_t>{});
    case DataType::ARRAY_FLOAT:
      return fn(ArrowFieldMapping<arrow::FloatArray, arrow::Type::FLOAT, true,
                                  float>{});
    case DataType::ARRAY_DOUBLE:
      return fn(ArrowFieldMapping<arrow::DoubleArray, arrow::Type::DOUBLE, true,
                                  double>{});
    default:
      return Status::InvalidArgument("Unsupported data type for field: ",
                                     field.name(), ": ", field.data_type());
  }
}

template <bool ValidateType, typename CheckRows, typename RowAt, typename DocAt>
Status ConvertArrowRowsImpl(const arrow::Array *array, const FieldSchema &field,
                            size_t count, CheckRows check_rows, RowAt row_at,
                            DocAt doc_at) {
  if (!array) {
    return Status::InvalidArgument("Arrow array is null for field: ",
                                   field.name());
  }
  const auto &name = field.name();
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    if constexpr (ValidateType) {
      auto s = ValidateArrowArrayType<M>(*array, field);
      if (!s.ok()) return s;
    }
    auto bounds = check_rows(*array);
    if (!bounds.ok()) return bounds;
    if (count == 0) {
      return Status::OK();
    }
    if constexpr (M::kIsList) {
      return SetListRows<typename M::ArrayType, typename M::ValueType>(
          static_cast<const arrow::ListArray &>(*array), name, count, row_at,
          doc_at);
    } else {
      return SetScalarRows(static_cast<const typename M::ArrayType &>(*array),
                           name, count, row_at, doc_at);
    }
  });
}

}  // namespace

Status ConvertVectorDataBufferToDocFieldChecked(
    const FieldSchema &field, const vector_column_params::VectorDataBuffer &buf,
    Doc *doc) {
  return ConvertVectorDataBufferImpl<VectorConvertPolicy::kChecked>(field, buf,
                                                                    doc);
}

Status ConvertVectorDataBufferToDocField(
    const FieldSchema::Ptr &field,
    const vector_column_params::VectorDataBuffer &buf, Doc *doc) {
  return ConvertVectorDataBufferImpl<VectorConvertPolicy::kLegacy>(*field, buf,
                                                                   doc);
}

Status ConvertArrowColumnToDocFields(const arrow::Array *array,
                                     const FieldSchema &field,
                                     DocPtrList::iterator doc_it) {
  return ConvertArrowRowsImpl</*ValidateType=*/false>(
      array, field, array ? static_cast<size_t>(array->length()) : 0,
      [](const arrow::Array &) { return Status::OK(); },
      [](size_t i) { return static_cast<int64_t>(i); },
      [doc_it](size_t i) { return doc_it[static_cast<ptrdiff_t>(i)].get(); });
}

Status ConvertArrowColumnToDocPtrs(const arrow::Array *array,
                                   const FieldSchema &field, Doc *const *docs) {
  return ConvertArrowRowsImpl</*ValidateType=*/true>(
      array, field, array ? static_cast<size_t>(array->length()) : 0,
      [](const arrow::Array &) { return Status::OK(); },
      [](size_t i) { return static_cast<int64_t>(i); },
      [docs](size_t i) { return docs[i]; });
}

Status ConvertArrowColumnRowsToDocPtrs(const arrow::Array *array,
                                       const FieldSchema &field,
                                       const uint32_t *rows, size_t count,
                                       Doc *const *docs) {
  return ConvertArrowRowsImpl</*ValidateType=*/true>(
      array, field, count,
      [&field, rows, count](const arrow::Array &arr) -> Status {
        const int64_t arr_len = arr.length();
        for (size_t i = 0; i < count; ++i) {
          if (static_cast<int64_t>(rows[i]) >= arr_len) {
            return Status::InternalError(
                "Row index out of bounds for field: ", field.name(),
                " row=", rows[i], " len=", arr_len);
          }
        }
        return Status::OK();
      },
      [rows](size_t i) { return static_cast<int64_t>(rows[i]); },
      [docs](size_t i) { return docs[i]; });
}

Status ConvertArrowChunkRowsToDocPtrs(
    const std::vector<const arrow::Array *> &chunks, const FieldSchema &field,
    const ArrowChunkLocation *locs, size_t count, Doc *const *docs) {
  if (count == 0) {
    return Status::OK();
  }
  const auto &name = field.name();
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    uint64_t validated_mask = 0;
    std::vector<uint8_t> validated_vec;
    if (chunks.size() > 64) {
      validated_vec.assign(chunks.size(), 0);
    }
    for (size_t i = 0; i < count; ++i) {
      const int chunk_idx = locs[i].chunk_index;
      const int64_t offset = locs[i].offset;
      if (chunk_idx < 0 || static_cast<size_t>(chunk_idx) >= chunks.size()) {
        return Status::InternalError("Chunk index out of bounds for field: ",
                                     name, " chunk=", chunk_idx);
      }
      const arrow::Array *arr = chunks[static_cast<size_t>(chunk_idx)];
      if (!arr) {
        return Status::InvalidArgument("Arrow array is null for field: ", name);
      }
      const bool already_validated =
          chunks.size() <= 64
              ? ((validated_mask & (uint64_t{1} << chunk_idx)) != 0)
              : (validated_vec[static_cast<size_t>(chunk_idx)] != 0);
      if (!already_validated) {
        auto s = ValidateArrowArrayType<M>(*arr, field);
        if (!s.ok()) return s;
        if (chunks.size() <= 64) {
          validated_mask |= (uint64_t{1} << chunk_idx);
        } else {
          validated_vec[static_cast<size_t>(chunk_idx)] = 1;
        }
      }
      if (offset < 0 || offset >= arr->length()) {
        return Status::InternalError(
            "Row index out of bounds for field: ", name, " row=", offset,
            " len=", arr->length());
      }
      if (arr->null_count() != 0 && arr->IsNull(offset)) {
        continue;
      }
      if constexpr (M::kIsList) {
        SetListDocFieldFromRange<typename M::ArrayType, typename M::ValueType>(
            static_cast<const arrow::ListArray &>(*arr), offset, name, docs[i]);
      } else {
        SetScalarValue(static_cast<const typename M::ArrayType *>(arr), offset,
                       name, docs[i]);
      }
    }
    return Status::OK();
  });
}

}  // namespace zvec
