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
#include <cstring>
#include <string>
#include <vector>

namespace zvec {

namespace {

template <typename T>
Status DenseVectorDataConverter(
    const FieldSchema::Ptr &field,
    const vector_column_params::DenseVectorBuffer &buffer, Doc *doc) {
  const size_t data_size = buffer.data.size() / sizeof(T);
  std::vector<T> vector_data(data_size);
  if (data_size > 0) {
    std::memcpy(vector_data.data(), buffer.data.data(), data_size * sizeof(T));
  }
  doc->set(field->name(), std::move(vector_data));
  return Status::OK();
}

template <typename IndexType, typename ValueType>
Status SparseVectorDataConverter(
    const FieldSchema::Ptr &field,
    const vector_column_params::SparseVectorBuffer &buffer, Doc *doc) {
  const size_t indices_size = buffer.indices.size() / sizeof(IndexType);
  std::vector<IndexType> indices_vector(indices_size);
  if (indices_size > 0) {
    std::memcpy(indices_vector.data(), buffer.indices.data(),
                indices_size * sizeof(IndexType));
  }

  const size_t values_size = buffer.values.size() / sizeof(ValueType);
  std::vector<ValueType> values_vector(values_size);
  if (values_size > 0) {
    std::memcpy(values_vector.data(), buffer.values.data(),
                values_size * sizeof(ValueType));
  }

  std::pair<std::vector<IndexType>, std::vector<ValueType>> sparse_vector_pair(
      std::move(indices_vector), std::move(values_vector));
  doc->set(field->name(), std::move(sparse_vector_pair));
  return Status::OK();
}

template <typename T>
Status DenseVectorDataConverterChecked(
    const FieldSchema &field,
    const vector_column_params::DenseVectorBuffer &buffer,
    size_t expected_elements, Doc *doc) {
  if (buffer.data.empty()) {
    return Status::OK();
  }
  if (buffer.data.size() % sizeof(T) != 0 ||
      buffer.data.size() / sizeof(T) != expected_elements) {
    return Status::InvalidArgument("Vector dimension not match [", field.name(),
                                   "]: expected dimension=", expected_elements,
                                   " vs actual bytes=", buffer.data.size());
  }
  std::vector<T> vector_data(expected_elements);
  std::memcpy(vector_data.data(), buffer.data.data(), buffer.data.size());
  doc->set(field.name(), std::move(vector_data));
  return Status::OK();
}

template <typename ValueType>
Status SparseVectorDataConverterChecked(
    const FieldSchema &field,
    const vector_column_params::SparseVectorBuffer &buffer, Doc *doc) {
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
  const size_t count = buffer.indices.size() / sizeof(uint32_t);
  if (count != buffer.values.size() / sizeof(ValueType)) {
    return Status::InvalidArgument(
        "Sparse vector indices and values size mismatch [", field.name(),
        "]: indices count=", count,
        " vs values count=", buffer.values.size() / sizeof(ValueType));
  }
  std::vector<uint32_t> indices_vector(count);
  std::memcpy(indices_vector.data(), buffer.indices.data(),
              count * sizeof(uint32_t));
  std::vector<ValueType> values_vector(count);
  std::memcpy(values_vector.data(), buffer.values.data(),
              count * sizeof(ValueType));
  doc->set(field.name(),
           std::make_pair(std::move(indices_vector), std::move(values_vector)));
  return Status::OK();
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

//! Column-level scalar setter: checks null_count() once, so all-valid
//! columns are filled without per-row null checks.
template <typename ArrowArrayT>
Status SetScalarColumn(const arrow::Array *array, const std::string &name,
                       DocPtrList::iterator doc_it) {
  auto *typed_array = static_cast<const ArrowArrayT *>(array);
  const bool no_null = typed_array->null_count() == 0;
  for (int64_t i = 0; i < typed_array->length(); ++i, ++doc_it) {
    if (no_null || !typed_array->IsNull(i)) {
      SetScalarValue(typed_array, i, name, doc_it->get());
    }
  }
  return Status::OK();
}

//! Column-level list setter. null_count() refers to row-level nulls (whole
//! list null for a row); list elements never store nulls in zvec.
template <typename ArrowArrayT, typename T>
Status SetListColumn(const arrow::Array *array, const std::string &name,
                     DocPtrList::iterator doc_it) {
  auto *list_array = static_cast<const arrow::ListArray *>(array);
  const bool no_null = list_array->null_count() == 0;
  for (int64_t i = 0; i < list_array->length(); ++i, ++doc_it) {
    if (no_null || !list_array->IsNull(i)) {
      auto values_slice = list_array->value_slice(i);
      auto *values = static_cast<const ArrowArrayT *>(values_slice.get());
      doc_it->get()->set(name, ExtractTypedArrayValues<ArrowArrayT, T>(values));
    }
  }
  return Status::OK();
}

template <typename ArrowArrayT>
Status SetScalarColumnPtrs(const arrow::Array *array, const std::string &name,
                           Doc *const *docs) {
  auto *typed_array = static_cast<const ArrowArrayT *>(array);
  const bool no_null = typed_array->null_count() == 0;
  for (int64_t i = 0; i < typed_array->length(); ++i) {
    if (no_null || !typed_array->IsNull(i)) {
      SetScalarValue(typed_array, i, name, docs[i]);
    }
  }
  return Status::OK();
}

template <typename ArrowArrayT, typename T>
Status SetListColumnPtrs(const arrow::Array *array, const std::string &name,
                         Doc *const *docs) {
  auto *list_array = static_cast<const arrow::ListArray *>(array);
  const bool no_null = list_array->null_count() == 0;
  for (int64_t i = 0; i < list_array->length(); ++i) {
    if (no_null || !list_array->IsNull(i)) {
      auto values_slice = list_array->value_slice(i);
      auto *values = static_cast<const ArrowArrayT *>(values_slice.get());
      docs[i]->set(name, ExtractTypedArrayValues<ArrowArrayT, T>(values));
    }
  }
  return Status::OK();
}

template <typename ArrowArrayT>
Status SetScalarRowsPtrs(const arrow::Array *array, const std::string &name,
                         const uint32_t *rows, size_t count, Doc *const *docs) {
  auto *typed_array = static_cast<const ArrowArrayT *>(array);
  const bool no_null = typed_array->null_count() == 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t row = static_cast<int64_t>(rows[i]);
    if (no_null || !typed_array->IsNull(row)) {
      SetScalarValue(typed_array, row, name, docs[i]);
    }
  }
  return Status::OK();
}

template <typename ArrowArrayT, typename T>
Status SetListRowsPtrs(const arrow::Array *array, const std::string &name,
                       const uint32_t *rows, size_t count, Doc *const *docs) {
  auto *list_array = static_cast<const arrow::ListArray *>(array);
  const bool no_null = list_array->null_count() == 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t row = static_cast<int64_t>(rows[i]);
    if (no_null || !list_array->IsNull(row)) {
      auto values_slice = list_array->value_slice(row);
      auto *values = static_cast<const ArrowArrayT *>(values_slice.get());
      docs[i]->set(name, ExtractTypedArrayValues<ArrowArrayT, T>(values));
    }
  }
  return Status::OK();
}

template <typename ArrowArrayT, typename T>
Status SetSingleListValue(const arrow::Array *array, int64_t row,
                          const std::string &name, Doc *doc) {
  auto *list_array = static_cast<const arrow::ListArray *>(array);
  if (list_array->IsNull(row)) {
    return Status::OK();
  }
  auto values_slice = list_array->value_slice(row);
  auto *values = static_cast<const ArrowArrayT *>(values_slice.get());
  doc->set(name, ExtractTypedArrayValues<ArrowArrayT, T>(values));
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

}  // namespace

Status ConvertVectorDataBufferToDocFieldChecked(
    const FieldSchema &field, const vector_column_params::VectorDataBuffer &buf,
    Doc *doc) {
  if (std::holds_alternative<vector_column_params::DenseVectorBuffer>(
          buf.vector_buffer)) {
    const auto &dense_buffer =
        std::get<vector_column_params::DenseVectorBuffer>(buf.vector_buffer);
    const size_t dim = static_cast<size_t>(field.dimension());
    switch (field.data_type()) {
      case DataType::VECTOR_BINARY32:
        return DenseVectorDataConverterChecked<uint32_t>(
            field, dense_buffer, dim / sizeof(uint32_t), doc);
      case DataType::VECTOR_BINARY64:
        return DenseVectorDataConverterChecked<uint64_t>(
            field, dense_buffer, dim / sizeof(uint64_t), doc);
      case DataType::VECTOR_FP16:
        return DenseVectorDataConverterChecked<float16_t>(field, dense_buffer,
                                                          dim, doc);
      case DataType::VECTOR_FP32:
        return DenseVectorDataConverterChecked<float>(field, dense_buffer, dim,
                                                      doc);
      case DataType::VECTOR_FP64:
        return DenseVectorDataConverterChecked<double>(field, dense_buffer, dim,
                                                       doc);
      case DataType::VECTOR_INT8:
        return DenseVectorDataConverterChecked<int8_t>(field, dense_buffer, dim,
                                                       doc);
      case DataType::VECTOR_INT16:
        return DenseVectorDataConverterChecked<int16_t>(field, dense_buffer,
                                                        dim, doc);
      default:
        return Status::InvalidArgument(
            "Unsupported dense vector element type: ", field.data_type());
    }
  } else if (std::holds_alternative<vector_column_params::SparseVectorBuffer>(
                 buf.vector_buffer)) {
    const auto &sparse_buffer =
        std::get<vector_column_params::SparseVectorBuffer>(buf.vector_buffer);
    switch (field.data_type()) {
      case DataType::SPARSE_VECTOR_FP16:
        return SparseVectorDataConverterChecked<float16_t>(field, sparse_buffer,
                                                           doc);
      case DataType::SPARSE_VECTOR_FP32:
        return SparseVectorDataConverterChecked<float>(field, sparse_buffer,
                                                       doc);
      default:
        return Status::InvalidArgument(
            "Unsupported sparse vector element type: ", field.data_type());
    }
  }
  return Status::InvalidArgument("Unsupported vector buffer type");
}

Status ConvertVectorDataBufferToDocField(
    const FieldSchema::Ptr &field,
    const vector_column_params::VectorDataBuffer &buf, Doc *doc) {
  if (std::holds_alternative<vector_column_params::DenseVectorBuffer>(
          buf.vector_buffer)) {
    const auto &dense_buffer =
        std::get<vector_column_params::DenseVectorBuffer>(buf.vector_buffer);
    switch (field->data_type()) {
      case DataType::VECTOR_BINARY32:
        return DenseVectorDataConverter<uint32_t>(field, dense_buffer, doc);
      case DataType::VECTOR_BINARY64:
        return DenseVectorDataConverter<uint64_t>(field, dense_buffer, doc);
      case DataType::VECTOR_FP16:
        return DenseVectorDataConverter<float16_t>(field, dense_buffer, doc);
      case DataType::VECTOR_FP32:
        return DenseVectorDataConverter<float>(field, dense_buffer, doc);
      case DataType::VECTOR_FP64:
        return DenseVectorDataConverter<double>(field, dense_buffer, doc);
      case DataType::VECTOR_INT8:
        return DenseVectorDataConverter<int8_t>(field, dense_buffer, doc);
      case DataType::VECTOR_INT16:
        return DenseVectorDataConverter<int16_t>(field, dense_buffer, doc);
      default:
        return Status::InvalidArgument(
            "Unsupported dense vector element type: ", field->data_type());
    }
  } else if (std::holds_alternative<vector_column_params::SparseVectorBuffer>(
                 buf.vector_buffer)) {
    const auto &sparse_buffer =
        std::get<vector_column_params::SparseVectorBuffer>(buf.vector_buffer);
    switch (field->data_type()) {
      case DataType::SPARSE_VECTOR_FP16:
        return SparseVectorDataConverter<uint32_t, float16_t>(
            field, sparse_buffer, doc);
      case DataType::SPARSE_VECTOR_FP32:
        return SparseVectorDataConverter<uint32_t, float>(field, sparse_buffer,
                                                          doc);
      default:
        return Status::InvalidArgument(
            "Unsupported sparse vector element type: ", field->data_type());
    }
  }
  return Status::InvalidArgument("Unsupported vector buffer type");
}

Status ValidateArrowArrayMatchesField(const arrow::Array &array,
                                      const FieldSchema &field) {
  auto type = array.type();
  if (!type) {
    return Status::InternalError("Arrow array has null type for field: ",
                                 field.name());
  }
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    if constexpr (M::kIsList) {
      if (type->id() != arrow::Type::LIST) {
        return Status::InternalError(
            "Arrow list type mismatch for field: ", field.name(),
            " actual=", type->ToString());
      }
      const auto &list_type = static_cast<const arrow::ListType &>(*type);
      if (!list_type.value_type() ||
          list_type.value_type()->id() != M::kArrowTypeId) {
        return Status::InternalError(
            "Arrow list element type mismatch for field: ", field.name(),
            " actual=", type->ToString());
      }
      return Status::OK();
    } else {
      if (type->id() != M::kArrowTypeId) {
        return Status::InternalError(
            "Arrow type mismatch for field: ", field.name(),
            " actual=", type->ToString());
      }
      return Status::OK();
    }
  });
}

Status ConvertArrowColumnToDocFields(const arrow::Array *array,
                                     const FieldSchema &field,
                                     DocPtrList::iterator doc_it) {
  if (!array) {
    return Status::InvalidArgument("Arrow array is null for field: ",
                                   field.name());
  }
  const auto &name = field.name();
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    if constexpr (M::kIsList) {
      return SetListColumn<typename M::ArrayType, typename M::ValueType>(
          array, name, doc_it);
    } else {
      return SetScalarColumn<typename M::ArrayType>(array, name, doc_it);
    }
  });
}

Status ConvertArrowColumnToDocPtrs(const arrow::Array *array,
                                   const FieldSchema &field, Doc *const *docs) {
  if (!array) {
    return Status::InvalidArgument("Arrow array is null for field: ",
                                   field.name());
  }
  auto type_status = ValidateArrowArrayMatchesField(*array, field);
  if (!type_status.ok()) {
    return type_status;
  }
  const auto &name = field.name();
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    if constexpr (M::kIsList) {
      return SetListColumnPtrs<typename M::ArrayType, typename M::ValueType>(
          array, name, docs);
    } else {
      return SetScalarColumnPtrs<typename M::ArrayType>(array, name, docs);
    }
  });
}

Status ConvertArrowColumnRowsToDocPtrs(const arrow::Array *array,
                                       const FieldSchema &field,
                                       const uint32_t *rows, size_t count,
                                       Doc *const *docs) {
  if (!array) {
    return Status::InvalidArgument("Arrow array is null for field: ",
                                   field.name());
  }
  auto type_status = ValidateArrowArrayMatchesField(*array, field);
  if (!type_status.ok()) {
    return type_status;
  }
  const int64_t arr_len = array->length();
  for (size_t i = 0; i < count; ++i) {
    if (static_cast<int64_t>(rows[i]) >= arr_len) {
      return Status::InternalError(
          "Row index out of bounds for field: ", field.name(), " row=", rows[i],
          " len=", arr_len);
    }
  }
  if (count == 0) {
    return Status::OK();
  }
  const auto &name = field.name();
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    if constexpr (M::kIsList) {
      return SetListRowsPtrs<typename M::ArrayType, typename M::ValueType>(
          array, name, rows, count, docs);
    } else {
      return SetScalarRowsPtrs<typename M::ArrayType>(array, name, rows, count,
                                                      docs);
    }
  });
}

Status ConvertArrowValueToDocField(const arrow::Array *array, int64_t row,
                                   const FieldSchema &field, Doc *doc) {
  if (!array) {
    return Status::InvalidArgument("Arrow array is null for field: ",
                                   field.name());
  }
  auto type_status = ValidateArrowArrayMatchesField(*array, field);
  if (!type_status.ok()) {
    return type_status;
  }
  if (row < 0 || row >= array->length()) {
    return Status::InternalError(
        "Row index out of bounds for field: ", field.name(), " row=", row,
        " len=", array->length());
  }
  const auto &name = field.name();
  return DispatchArrowFieldType(field, [&](auto mapping) -> Status {
    using M = decltype(mapping);
    if constexpr (M::kIsList) {
      return SetSingleListValue<typename M::ArrayType, typename M::ValueType>(
          array, row, name, doc);
    } else {
      if (!array->IsNull(row)) {
        SetScalarValue(static_cast<const typename M::ArrayType *>(array), row,
                       name, doc);
      }
      return Status::OK();
    }
  });
}

}  // namespace zvec
