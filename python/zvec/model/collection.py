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

import contextlib
import warnings
from collections.abc import Iterator, Sequence
from typing import Optional, Union, overload

import numpy as np

from zvec._zvec import _Collection
from zvec._zvec.param import _GroupByVectorQuery

from ..executor import QueryContext, QueryExecutor
from ..extension import ReRanker
from ..typing import Status
from ._validation import explain_utf8_conversion_error
from .convert import convert_to_cpp_doc, convert_to_py_doc
from .doc import Doc, DocList, GroupResult
from .param import (
    AddColumnOption,
    AlterColumnOption,
    CollectionOption,
    FlatIndexParam,
    FtsIndexParam,
    HnswIndexParam,
    HnswRabitqIndexParam,
    IndexOption,
    InvertIndexParam,
    IVFIndexParam,
    IvfRabitqIndexParam,
    OptimizeOption,
)
from .param.query import Query
from .schema import CollectionSchema, CollectionStats, FieldSchema

__all__ = ["Collection"]


def _require_positive_integer(value, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


class DocIterator(Iterator[Doc], contextlib.AbstractContextManager["DocIterator"]):
    """Iterator over all documents in a collection.

    Returned by :meth:`Collection.iter_docs`. Supports the iterator protocol,
    explicit :meth:`close`, and the context-manager protocol (preferred):

        with collection.iter_docs() as docs:
            for doc in docs:
                ...

    Closing the iterator releases the collection's active-iterator slot;
    while any iterator is open, schema changes, destroy and close are
    rejected and optimize fails at its start, so
    deterministic closing matters.
    """

    def __init__(self, core_iterator, schema):
        self._core_iterator = core_iterator
        self._schema = schema
        self._closed = False

    def __next__(self) -> Doc:
        if self._closed:
            raise StopIteration

        try:
            while True:
                core_doc = next(self._core_iterator)
                py_doc = convert_to_py_doc(core_doc, self._schema)
                if py_doc is not None:
                    return py_doc
        except BaseException:
            # StopIteration is a BaseException subclass, so this also covers
            # normal exhaustion; always release the slot before propagating.
            self.close()
            raise

    def close(self):
        """Release the underlying iterator (idempotent)."""
        if not self._closed:
            self._closed = True
            self._core_iterator.close()

    def __exit__(self, exc_type, exc_value, traceback):
        # AbstractContextManager's default __exit__ does not release
        # resources, so it must be overridden here.
        self.close()
        return False

    def __del__(self):
        # Best-effort fallback only; never rely on this for deterministic
        # resource release -- use close() or a with-statement.
        with contextlib.suppress(Exception):
            self.close()


class Collection:
    """Represents an opened collection in Zvec.

    A `Collection` provides methods for data definition (DDL), data manipulation (DML),
    and querying (DQL). It is obtained via `create_and_open()` or `open()`.

    This class is not meant to be instantiated directly; use factory functions instead.
    """

    def __init__(self, obj: _Collection):
        self._obj = obj
        self._schema = None
        self._querier = None

    def close(self) -> None:
        """Close the collection and release its native resources.

        Flushes pending writes and releases the collection's file lock so the
        path can be reopened or removed, even if other references to this
        collection still exist. Closing an already-closed collection is a
        no-op.
        """
        if self._obj is not None:
            self._obj.Close()
        self._obj = None
        self._schema = None
        self._querier = None

    @classmethod
    def _from_core(cls, core_collection: _Collection) -> Collection:
        if not core_collection:
            raise ValueError("Collection is None")
        inst = cls.__new__(cls)
        inst._obj = core_collection
        schema = CollectionSchema._from_core(core_collection.Schema())
        inst._schema = schema
        inst._querier = QueryExecutor(schema)
        return inst

    @property
    def path(self) -> str:
        """str: The filesystem path of the collection."""
        return self._obj.Path()

    @property
    def option(self) -> CollectionOption:
        """CollectionOption: The options used to open the collection."""
        return self._obj.Options()

    @property
    def schema(self) -> CollectionSchema:
        """CollectionSchema: The schema defining the structure of the collection."""
        return self._schema

    @property
    def stats(self) -> CollectionStats:
        """CollectionStats: Runtime statistics about the collection (e.g., doc count, size)."""
        return self._obj.Stats()

    # ========== Collection DDL Methods ==========
    def destroy(self) -> None:
        """Permanently delete the collection from disk.

        Warning:
            This operation is irreversible. All data will be lost.
        """
        self._obj.Destroy()

    def sync_wal(self) -> None:
        """Sync pending records in the active WAL file without a checkpoint."""
        if self._obj is None:
            raise ValueError("sync_wal collection is closed")
        self._obj.SyncWal()

    def flush(self) -> None:
        """Force all pending writes to disk.

        Ensures durability of recent inserts/updates.
        """
        self._obj.Flush()

    # ========== Index DDL Methods ==========
    def create_index(
        self,
        field_name: str,
        index_param: Union[
            HnswIndexParam,
            HnswRabitqIndexParam,
            IvfRabitqIndexParam,
            IVFIndexParam,
            FlatIndexParam,
            InvertIndexParam,
            FtsIndexParam,
        ],
        option: IndexOption = IndexOption(),
    ) -> None:
        """Create an index on a field.

        Vector index types (HNSW, HNSW_RABITQ, IVF, IVF_RABITQ, FLAT) can only be applied to vector fields.
        Inverted index (`InvertIndexParam`) is for scalar fields.
        FTS index (`FtsIndexParam`) is for full-text search on STRING fields.

        Args:
            field_name (str): Name of the field to index.
            index_param (Union[HnswIndexParam, HnswRabitqIndexParam, IvfRabitqIndexParam, IVFIndexParam, FlatIndexParam, InvertIndexParam, FtsIndexParam]):
                Index configuration.
            option (Optional[IndexOption], optional): Index creation options.
                Defaults to ``IndexOption()``.

        """
        self._obj.CreateIndex(field_name, index_param, option)
        self._schema = CollectionSchema._from_core(self._obj.Schema())
        self._querier._schema = self._schema

    def drop_index(self, field_name: str) -> None:
        """Remove the index from a field.

        Args:
            field_name (str): Name of the indexed field.
        """
        self._obj.DropIndex(field_name)
        self._schema = CollectionSchema._from_core(self._obj.Schema())
        self._querier._schema = self._schema

    def optimize(self, option: OptimizeOption = OptimizeOption()) -> None:
        """Optimize the collection (e.g., merge segments, rebuild index).

        For a collection with legacy RocksDB full-text indexes, this also
        upgrades the writer and converts the indexes to the new on-disk format.
        Opening a legacy collection alone keeps its existing writer. New
        collections with full-text indexes already use the new format.

        Warning:
            Older releases cannot open an upgraded collection. The writer
            upgrade may commit before all segments finish merging. Before
            calling this method, close the collection and back up its entire
            directory, then reopen it. To roll back, restore the backup with
            the collection closed and replay any later changes.

        New full-text writes support analyzed terms of at most 4,000 bytes.
        Longer legacy terms remain searchable but prevent the upgrade. Rebuild
        the affected indexes with a tokenizer that produces shorter terms
        before retrying. The new writer limits each serialized document to
        64 MiB minus 84 bytes, including non-text fields and unchanged fields
        in an update. The default 128 MiB analysis workspace is a separate
        memory budget.

        Args:
            option (Optional[OptimizeOption], optional): Optimization options.
                Defaults to ``OptimizeOption()``.

        Raises:
            RuntimeError: Another optimize on this collection is waiting,
                running or cleaning up. The overlapping call fails immediately.
            InterruptedError: A cancellation request was accepted and cleanup
                has finished. The collection can be queried or optimized again.
        """
        self._obj.Optimize(option)

    def cancel_optimize(self) -> bool:
        """Request cancellation of an active optimize on this collection.

        Call from another thread while ``optimize()`` is running. To cancel from
        a Python signal handler, run ``optimize()`` on a worker thread so the
        main interpreter thread can execute the handler.
        The optimize call waits for any in-progress seal of buffered writes
        and attempts cleanup before raising ``InterruptedError``. If removing
        an unpublished vector index file fails, a later optimize or writable
        open retries removal.
        Some steps notice the request only when they finish: synchronous I/O,
        training or building an IVF, IVF_RABITQ or DiskANN index, and
        training the HNSW_RABITQ quantizer. Build tasks queued behind other
        work in the shared optimize thread pool can also delay the return.

        Returns:
            bool: True if this call requested cancellation before commit.
                False if optimize is idle, already cancelling, or committing,
                or if this collection has been closed. An optimize still
                waiting for another maintenance operation counts as idle and
                is not affected.
        """
        collection = self._obj
        return collection is not None and collection.CancelOptimize()

    # ========== COLUMN DDL Methods ==========
    def add_column(
        self,
        field_schema: FieldSchema,
        expression: str = "",
        option: AddColumnOption = AddColumnOption(),
    ) -> None:
        """Add a new column to the collection.

        The column is populated using the provided expression (e.g., SQL-like formula).

        Args:
            field_schema (FieldSchema): Schema definition for the new column.
            expression (str): Expression to compute values for existing documents.
            option (Optional[AddColumnOption], optional): Options for the operation.
                Defaults to ``AddColumnOption()``.
        """
        self._obj.AddColumn(field_schema._get_object(), expression, option)
        self._schema = CollectionSchema._from_core(self._obj.Schema())
        self._querier._schema = self._schema

    def drop_column(self, field_name: str) -> None:
        """Remove a column from the collection.

        Args:
            field_name (str): Name of the column to drop.
        """
        self._obj.DropColumn(field_name)
        self._schema = CollectionSchema._from_core(self._obj.Schema())
        self._querier._schema = self._schema

    def alter_column(
        self,
        old_name: str,
        new_name: Optional[str] = None,
        field_schema: Optional[FieldSchema] = None,
        option: AlterColumnOption = AlterColumnOption(),
    ) -> None:
        """Rename a column, update its schema.

        This method supports three atomic operations:
          1. Rename only (when `field_schema` is None).
          2. Modify schema only (when `new_name` is None or empty string).

        Args:
            old_name (str): The current name of the column to be altered.
            new_name (Optional[str]): The new name for the column.
                - If provided and non-empty, the column will be renamed.
                - If `None` or empty string, no rename occurs.
            field_schema (Optional[FieldSchema]): The new schema definition.
                - If provided, the column's type, dimension, or other properties will be updated.
                - If `None`, only renaming (if requested) is performed.
            option (AlterColumnOption, optional): Options controlling the alteration behavior.
                Defaults to ``AlterColumnOption()``.

        **Limitation**: This operation **only supports scalar numeric columns**. such as:
        - `DOUBLE`, `FLOAT`,
        - `INT32`, `INT64`, `UINT32`, `UINT64`

        Note:
            - Schema modification may trigger data migration or index rebuild.

        Examples:
            >>> # Rename column only
            >>> results = collection.alter_column(old_name="id", new_name="doc_id")

            >>> # Modify schema only
            >>> new_schema = FieldSchema(name="doc_id", dtype=DataType.INT64)
            >>> collection.alter_column("id", field_schema=new_schema)
        """
        if new_name is not None and not isinstance(new_name, str):
            raise TypeError("Invalid schema: new column name must be str")
        if field_schema is not None and not isinstance(field_schema, FieldSchema):
            raise TypeError("Invalid schema: field_schema must be a FieldSchema")
        try:
            self._obj.AlterColumn(
                old_name,
                "" if new_name is None else new_name,
                field_schema._get_object() if field_schema is not None else None,
                option,
            )
        except TypeError:
            explain_utf8_conversion_error(old_name, "Invalid schema: column name")
            explain_utf8_conversion_error(new_name, "Invalid schema: field name")
            raise
        self._schema = CollectionSchema._from_core(self._obj.Schema())
        self._querier._schema = self._schema

    # ========== Collection DDL Methods ==========
    @overload
    def insert(self, docs: Doc) -> Status:
        pass

    @overload
    def insert(self, docs: list[Doc]) -> list[Status]:
        pass

    def insert(self, docs: Union[Doc, list[Doc]]) -> Union[Status, list[Status]]:
        """Insert new documents into the collection.

        Documents must have unique IDs and conform to the schema.

        Args:
            docs (Union[Doc, list[Doc]]): One or more documents to insert.

        Returns:
            Union[Status, list[Status]]: If a single Doc was given, returns its Status;
            if a list was given, returns a list of Status objects.
        """
        is_single = isinstance(docs, Doc)
        doc_list = [docs] if is_single else docs
        results = self._obj.Insert(
            [convert_to_cpp_doc(doc, self.schema) for doc in doc_list]
        )
        return results[0] if is_single else results

    @overload
    def upsert(self, docs: Doc) -> Status:
        pass

    @overload
    def upsert(self, docs: list[Doc]) -> list[Status]:
        pass

    def upsert(self, docs: Union[Doc, list[Doc]]) -> Union[Status, list[Status]]:
        """Insert new documents or update existing ones by ID.

        Args:
            docs (Union[Doc, list[Doc]]): Documents to upsert.

        Returns:
            Union[Status, list[Status]]: If a single Doc was given, returns its Status;
            if a list was given, returns a list of Status objects.
        """
        is_single = isinstance(docs, Doc)
        doc_list = [docs] if is_single else docs
        results = self._obj.Upsert(
            [convert_to_cpp_doc(doc, self.schema) for doc in doc_list]
        )
        return results[0] if is_single else results

    @overload
    def update(self, docs: Doc) -> Status:
        pass

    @overload
    def update(self, docs: list[Doc]) -> list[Status]:
        pass

    def update(self, docs: Union[Doc, list[Doc]]) -> Union[Status, list[Status]]:
        """Update existing documents by ID.

        Only specified fields are updated; others remain unchanged.

        Args:
            docs (Union[Doc, list[Doc]]): Documents containing updated fields.

        Returns:
            Union[Status, list[Status]]: If a single Doc was given, returns its Status;
            if a list was given, returns a list of Status objects.
        """
        is_single = isinstance(docs, Doc)
        doc_list = [docs] if is_single else docs
        results = self._obj.Update(
            [convert_to_cpp_doc(doc, self.schema) for doc in doc_list]
        )
        return results[0] if is_single else results

    @overload
    def delete(self, ids: str) -> Status:
        pass

    @overload
    def delete(self, ids: list[str]) -> list[Status]:
        pass

    def delete(self, ids: Union[str, list[str]]) -> Union[Status, list[Status]]:
        """Delete documents by ID.

        Args:
            ids (Union[str, list[str]]): One or more document IDs to delete.

        Returns:
            Union[Status, list[Status]]: If a single id was given, returns its Status;
            if a list was given, returns a list of Status objects.
        """
        is_single = isinstance(ids, str)
        id_list = [ids] if isinstance(ids, str) else ids
        results = self._obj.Delete(id_list)
        return results[0] if is_single else results

    def delete_by_filter(self, filter: str) -> None:
        """Delete documents matching a filter expression.

        Args:
            filter (str): Boolean expression (e.g., ``"age > 30"``).
        """
        self._obj.DeleteByFilter(filter)

    # ========== Collection DQL-fetch Methods ==========
    def fetch(
        self,
        ids: Union[str, list[str]],
        *,
        output_fields: Optional[list[str]] = None,
        include_vector: bool = True,
    ) -> dict[str, Doc]:
        """Retrieve documents by ID.

        Args:
            ids (Union[str, list[str]]): Document IDs to fetch.
            output_fields (Optional[list[str]], optional): Scalar fields to
                include. If None, all fields are returned. Defaults to None.
            include_vector (bool, optional): Whether to include vector data in
                results. Defaults to True.

        Returns:
            dict[str, Doc]: Mapping from ID to document. Missing IDs are omitted.
        """
        ids = [ids] if isinstance(ids, str) else ids
        docs = self._obj.Fetch(ids, output_fields, include_vector)
        return {
            doc_id: py_doc
            for doc_id, core_doc in docs.items()
            if (py_doc := convert_to_py_doc(core_doc, self.schema)) is not None
        }

    # ========== Collection DQL-Iterator Methods ==========
    def iter_docs(
        self,
        *,
        output_fields: Optional[list[str]] = None,
        include_vector: bool = True,
    ) -> DocIterator:
        """Iterate over all documents in the collection.

        Streams documents one by one using an isolated snapshot taken at call
        time: memory usage stays constant regardless of collection size, and
        data written after the iterator is created is not visible.

        Note: on a writable collection the snapshot seals the current writing
        segment (each call may produce a new small segment); read-only
        collections are scanned without any write.

        While any iterator is open, schema changes
        (create_index/drop_index/add_column/alter_column/drop_column) and
        destroy raise an error, optimize fails at its start, and close
        raises an error too (only releasing the collection outright waits
        for open iterators); conversely iter_docs raises an
        error while a maintenance operation (optimize, schema DDL, close
        or destroy) is running. Flush, writes and queries are not
        affected.
        The iterator is closed automatically when exhausted, so prefer
        the with-statement when iteration may end early.

        Args:
            output_fields (Optional[list[str]], optional): Scalar fields to
                include. If None, all fields are returned. Defaults to None.
            include_vector (bool, optional): Whether to include vector data in
                each document. Defaults to True.

        Returns:
            DocIterator: An iterator yielding each document in the collection.

        Examples:
            >>> with collection.iter_docs(include_vector=False) as docs:
            ...     for doc in docs:
            ...         print(doc.id, doc.field("title"))
        """
        iterator = self._obj.CreateIterator(output_fields, include_vector)
        return DocIterator(iterator, self.schema)

    # ========== Collection DQL-Query Methods ==========

    def query_internal_ids(
        self,
        query: Query,
        *,
        topk: int = 10,
        filter: Optional[str] = None,
        return_scores: bool = False,
    ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """Execute a single query and return internal numeric IDs.

        This API requires a read-only collection and accepts the same single
        :class:`Query` used by :meth:`query`, including scalar filters, sparse
        vectors and full-text search. Eligible dense queries use a specialized
        low-latency path; other query shapes use regular query semantics.
        Re-ranking and result-field materialization are not supported.

        The result is an owning int64 NumPy array. With
        ``return_scores=True``, it returns ``(ids, scores)`` where scores is an
        owning float32 NumPy array. Missing results are padded with ID ``-1``
        and score ``NaN``. Refinement parameters have the same semantics as
        :meth:`query`.

        Use :meth:`query` for documents, multiple queries, group-by, re-ranking,
        or fetching fields and vectors. Use :meth:`resolve_internal_ids` to
        convert these IDs to user primary keys.

        Examples:
            >>> query = zvec.Query("vector", vector=vector, param=param)
            >>> ids = collection.query_internal_ids(query, topk=10)
            >>> ids, scores = collection.query_internal_ids(
            ...     query, topk=10, return_scores=True
            ... )
        """
        if self._obj is None:
            msg = "query_internal_ids collection is closed"
            raise ValueError(msg)
        _require_positive_integer(topk, "topk")
        ctx = QueryContext(topk=topk, filter=filter, queries=[query])
        cpp_query = self._querier._build_search_query(ctx, query, self._obj)
        return self._obj.QueryInternalIds(cpp_query, return_scores)

    def resolve_internal_ids(
        self, ids: Union[Sequence[int], np.ndarray]
    ) -> list[Optional[str]]:
        """Convert internal numeric IDs to user primary keys.

        IDs are resolved against the same read-only collection snapshot used
        by :meth:`query_internal_ids`. Input order and length are preserved;
        padding ID ``-1`` and deleted or unknown IDs map to ``None``.

        Args:
            ids: A sequence or NumPy array of internal numeric IDs.

        Returns:
            list[Optional[str]]: Corresponding user primary keys.
        """
        if self._obj is None:
            raise ValueError("resolve_internal_ids collection is closed")
        return self._obj.ResolveInternalIds(ids)

    def query(
        self,
        queries: Optional[Union[Query, list[Query]]] = None,
        *,
        vectors: Optional[Union[Query, list[Query]]] = None,
        topk: int = 10,
        filter: Optional[str] = None,
        include_vector: bool = False,
        output_fields: Optional[list[str]] = None,
        reranker: Optional[ReRanker] = None,
    ) -> DocList:
        """Perform vector similarity search with optional filtering and re-ranking.

        At least one `Query` must be provided via `queries`.

        Args:
            queries (Optional[Union[Query, list[Query]]], optional):
                One or more vector queries. Defaults to None.
            vectors (Optional[Union[Query, list[Query]]], optional):
                Deprecated. Use `queries` instead.
            topk (int, optional): Number of nearest neighbors to return.
                Defaults to 10.
            filter (Optional[str], optional): Boolean expression to pre-filter candidates.
                Defaults to None.
            include_vector (bool, optional): Whether to include vector data in results.
                Defaults to False.
            output_fields (Optional[list[str]], optional): Scalar fields to include.
                If None, all fields are returned. Defaults to None.
            reranker (Optional[ReRanker], optional): Re-ranker to refine results.
                Defaults to None.

        Returns:
            DocList: Top-k matching documents, sorted by relevance score.

        Examples:
            >>> from zvec import Query
            >>> results = collection.query(
            ...     queries=Query(field_name="embedding", vector=[0.1, 0.2]),
            ...     topk=5,
            ...     filter="category == 'tech'",
            ...     output_fields=["title", "url"]
            ... )
        """
        _require_positive_integer(topk, "topk")
        if vectors is not None:
            warnings.warn(
                "The 'vectors' parameter is deprecated and will be removed in a future version. "
                "Use 'queries' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if queries is not None:
                raise ValueError("Cannot specify both 'queries' and 'vectors'.")
            queries = vectors

        ctx = QueryContext(
            topk=topk,
            filter=filter,
            queries=[queries] if isinstance(queries, Query) else queries,
            include_vector=include_vector,
            output_fields=output_fields,
            reranker=reranker,
        )
        return self._querier.execute(ctx, self._obj)

    def group_by_query(
        self,
        query: Query,
        group_by_field_name: str,
        group_count=2,
        topk_per_group=3,
        *,
        filter: Optional[str] = None,
        include_vector: bool = False,
        output_fields: Optional[list[str]] = None,
    ) -> list[GroupResult]:
        """Perform group-by vector search.

        Groups results by a scalar field value, returning the top-k documents
        within each group, ordered by similarity score.

        Accepts a single vector Query. Full-text search is not supported.

        Args:
            query (Query): Vector query.
            group_by_field_name (str): Scalar field used to group results.
            group_count (int): Maximum number of groups to return.
            topk_per_group (int): Maximum number of documents in each group.
            filter (Optional[str]): Boolean expression used to filter candidates.
            include_vector (bool): Whether returned documents include vectors.
            output_fields (Optional[list[str]]): Scalar fields to return.

        Returns:
            list[GroupResult]: Grouped documents sorted by score.

        Examples:
            >>> results = collection.group_by_query(
            ...     zvec.Query(
            ...         field_name="embedding",
            ...         vector=[0.1, 0.2, 0.3],
            ...         param=zvec.HnswQueryParam(ef=300),
            ...     ),
            ...     group_by_field_name="category",
            ...     group_count=5,
            ...     topk_per_group=3,
            ... )
            >>> for group in results:
            ...     print(group.group_by_value, len(group.docs))
        """
        query._validate()
        if query.has_fts():
            raise ValueError("Group by query does not support FTS")
        if not query.has_vector() and not query.has_id():
            raise ValueError("Group by query requires a vector or document id")
        if not group_by_field_name:
            raise ValueError("group_by_field_name cannot be empty")
        _require_positive_integer(group_count, "group_count")
        _require_positive_integer(topk_per_group, "topk_per_group")
        cpp_query = _GroupByVectorQuery()
        cpp_query.field_name = query.field_name
        cpp_query.group_by_field_name = group_by_field_name
        cpp_query.group_count = group_count
        cpp_query.topk_per_group = topk_per_group
        cpp_query.include_vector = include_vector
        if filter:
            cpp_query.filter = filter
        if output_fields is not None:
            cpp_query.output_fields = output_fields
        if query.param:
            cpp_query.query_params = query.param
        self._querier.set_query_vector(query, cpp_query, self._obj)

        raw_results = self._obj.GroupByQuery(cpp_query)

        return [
            GroupResult(
                group_by_value=group.group_by_value,
                docs=[convert_to_py_doc(doc, self.schema) for doc in group.docs],
            )
            for group in raw_results
        ]
