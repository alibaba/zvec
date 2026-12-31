# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import json
from typing import Optional, Union

from zvec._zvec.schema import _CollectionSchema, _FieldSchema

from .._validation import explain_utf8_conversion_error, format_name_for_error
from .field_schema import FieldSchema, VectorSchema

__all__ = [
    "CollectionSchema",
]


class CollectionSchema:
    """Defines the structure of a collection in Zvec.

    A collection schema specifies the name of the collection and its fields,
    including both scalar fields (e.g., int, string) and vector fields.
    Field names must be unique across both scalar and vector fields.

    Args:
        name (str): Name of the collection.
        fields (Optional[Union[FieldSchema, list[FieldSchema]]], optional):
            One or more scalar field definitions. Defaults to None.
        vectors (Optional[Union[VectorSchema, list[VectorSchema]]], optional):
            One or more vector field definitions. Defaults to None.
        max_doc_count_per_segment (Optional[int], optional):
            Maximum number of documents per segment (an internal storage unit).
            Adjust this advanced setting only if you understand the trade-offs.
            Smaller segments allow more parallel search and may lower latency at
            the cost of throughput. Larger segments may improve throughput but
            take longer to index.

    Raises:
        TypeError: If `fields` or `vectors` are of unsupported types.
        ValueError: If any field or vector name is duplicated.

    Examples:
        >>> from zvec import FieldSchema, VectorSchema, DataType, IndexType
        >>> id_field = FieldSchema("id", DataType.INT64, is_primary=True)
        >>> emb_field = VectorSchema("embedding", dim=128, data_type=DataType.VECTOR_FP32)
        >>> schema = CollectionSchema(
        ...     name="my_collection",
        ...     fields=id_field,
        ...     vectors=emb_field
        ... )
        >>> print(schema.name)
        my_collection
    """

    def __init__(
        self,
        name: str,
        fields: Optional[Union[FieldSchema, list[FieldSchema]]] = None,
        vectors: Optional[Union[VectorSchema, list[VectorSchema]]] = None,
        *,
        max_doc_count_per_segment: Optional[int] = None,
    ):
        if name is None or not isinstance(name, str):
            raise ValueError(
                f"Invalid schema: collection name must be str, got {type(name).__name__}"
            )

        # handle fields
        _fields_name: list[str] = []
        _fields_list: list[_FieldSchema] = []

        self._check_fields(fields, _fields_name, _fields_list)
        self._check_vectors(vectors, _fields_name, _fields_list)

        # init
        try:
            self._cpp_obj = _CollectionSchema(
                name=name,
                fields=_fields_list,
            )
        except TypeError:
            explain_utf8_conversion_error(name, "Invalid schema: collection name")
            raise

        if max_doc_count_per_segment is not None:
            self._cpp_obj.max_doc_count_per_segment = max_doc_count_per_segment

    def _check_fields(
        self,
        fields: Optional[Union[FieldSchema, list[FieldSchema]]],
        _fields_name: list[str],
        _fields_list: list[_FieldSchema],
    ) -> None:
        field_items = []

        if isinstance(fields, FieldSchema):
            field_items = [fields]
        elif isinstance(fields, list):
            field_items = fields
        elif fields is None:
            field_items = []
        else:
            raise TypeError(
                f"Invalid schema: invalid 'fields' type, expected FieldSchema or list[FieldSchema], "
                f"got {type(fields).__name__}"
            )

        for idx, field in enumerate(field_items):
            if not isinstance(field, FieldSchema):
                raise TypeError(
                    f"Invalid schema: invalid field type in 'fields' list, expected FieldSchema, "
                    f"got {type(field).__name__} at index {idx}"
                )

            if field.name in _fields_name:
                raise ValueError(
                    f"Invalid schema: duplicate field name {format_name_for_error(field.name)}: field names must be unique"
                )
            _fields_name.append(field.name)
            _fields_list.append(field._get_object())

    def _check_vectors(
        self,
        vectors: Optional[Union[VectorSchema, list[VectorSchema]]],
        _fields_name: list[str],
        _fields_list: list[_FieldSchema],
    ) -> None:
        # handle vector
        if isinstance(vectors, VectorSchema):
            vectors_items = [vectors]
        elif isinstance(vectors, list):
            vectors_items = vectors
        elif vectors is None:
            vectors_items = []
        else:
            raise TypeError(
                f"Invalid schema: invalid 'vectors' type, expected VectorSchema or list[VectorSchema], "
                f"got {type(vectors).__name__}"
            )

        for idx, vector in enumerate(vectors_items):
            if not isinstance(vector, VectorSchema):
                raise TypeError(
                    f"Invalid schema: invalid vector type in 'vectors' list, expected VectorSchema, "
                    f"got {type(vector).__name__} at index {idx}"
                )

            if vector.name in _fields_name:
                raise ValueError(
                    f"Invalid schema: duplicate vector name {format_name_for_error(vector.name)}, vector names must be unique "
                    f"(conflicts with existing field or vector)"
                )
            _fields_name.append(vector.name)
            _fields_list.append(vector._get_object())

    @classmethod
    def _from_core(cls, core_collection_schema: _CollectionSchema):
        inst = cls.__new__(cls)
        if not core_collection_schema:
            raise ValueError("Invalid schema: schema is null")
        inst._cpp_obj = core_collection_schema
        return inst

    @property
    def name(self) -> str:
        """str: The name of the collection."""
        return self._cpp_obj.name

    @property
    def max_doc_count_per_segment(self) -> int:
        return self._cpp_obj.max_doc_count_per_segment

    def field(self, name: str) -> Optional[FieldSchema]:
        """Retrieve a scalar field by name.

        Args:
            name (str): Name of the field.

        Returns:
            Optional[FieldSchema]: The field if found, otherwise None.
        """
        # Look the field up in the shared_ptr list rather than via
        # get_forward_field(): that returns a borrowed reference which
        # pybind11 cannot pass to APIs taking FieldSchema::Ptr (e.g. a new
        # CollectionSchema, add_column, WeightedReRanker.rerank).
        for _field in self._cpp_obj.forward_fields():
            if _field.name == name:
                return FieldSchema._from_core(_field)
        return None

    def vector(self, name: str) -> Optional[VectorSchema]:
        """Retrieve a vector field by name.

        Args:
            name (str): Name of the vector field.

        Returns:
            Optional[VectorSchema]: The vector field if found, otherwise None.
        """
        # See field(): return an owning (shared_ptr) handle, not a borrowed one.
        for _field in self._cpp_obj.vector_fields():
            if _field.name == name:
                return VectorSchema._from_core(_field)
        return None

    @property
    def fields(self) -> list[FieldSchema]:
        """list[FieldSchema]: All scalar (non-vector) fields in the schema."""
        _fields = self._cpp_obj.forward_fields()
        return [FieldSchema._from_core(_field) for _field in _fields]

    @property
    def vectors(self) -> list[VectorSchema]:
        """list[VectorSchema]: All vector fields in the schema."""
        _vectors = self._cpp_obj.vector_fields()
        return [VectorSchema._from_core(_vector) for _vector in _vectors]

    def _get_object(self) -> _CollectionSchema:
        return self._cpp_obj

    def __repr__(self) -> str:
        try:
            schema = {
                "name": self.name,
                "fields": {field.name: field.__dict__() for field in self.fields},
                "vectors": {vector.name: vector.__dict__() for vector in self.vectors},
            }
            return json.dumps(schema, indent=2, ensure_ascii=False)
        except Exception as e:
            return f"<CollectionSchema error during repr: {e}>"

    def __str__(self) -> str:
        return self.__repr__()
