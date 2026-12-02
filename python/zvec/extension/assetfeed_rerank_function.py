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

from typing import TYPE_CHECKING, Optional

from ..model.doc import Doc, DocList
from .assetfeed_function import AssetFeedFunctionBase
from .rerank_function import RerankFunction

if TYPE_CHECKING:
    from ..model.schema import FieldSchema, VectorSchema


_MAX_DOCUMENTS = 100


class AssetFeedReRanker(AssetFeedFunctionBase, RerankFunction):
    """Re-ranker using the AssetFeed rerank API.

    Sends the query and the text of each retrieved document to
    ``assetfeed/assetfeed-rerank-v1`` (https://assetfeed.com/models/reranker)
    and orders the documents by the returned relevance score. A request takes
    up to 100 documents; each is truncated at 4096 tokens.

    Args:
        query (str): Query text for re-ranking. **Required**.
        rerank_field (str): Document field used as the re-ranking text.
            **Required** (e.g. "content").
        model (str, optional): Defaults to ``"assetfeed/assetfeed-rerank-v1"``.
        api_key (Optional[str], optional): AssetFeed API key. If ``None``,
            reads the ``ASSETFEED_API_KEY`` environment variable.
            Keys: https://assetfeed.com/api-keys
        timeout (int, optional): HTTP request timeout in seconds. Defaults to 60.

    Raises:
        ValueError: If ``query`` is empty or the API key is not available.

    Note:
        - Documents with an empty ``rerank_field`` are skipped.
        - Documents with the same ID across sub-query lists are sent once.

    Example:
        >>> reranker = AssetFeedReRanker(query="machine learning", rerank_field="content")
        >>> # Use in collection.query(reranker=reranker)
    """

    def __init__(
        self,
        query: Optional[str] = None,
        rerank_field: Optional[str] = None,
        model: str = "assetfeed/assetfeed-rerank-v1",
        api_key: Optional[str] = None,
        timeout: int = 60,
    ):
        AssetFeedFunctionBase.__init__(
            self, model=model, api_key=api_key, timeout=timeout
        )
        self._rerank_field = rerank_field
        if not query:
            raise ValueError("Query is required for AssetFeedReRanker")
        self._query = query

    @property
    def rerank_field(self) -> Optional[str]:
        """Optional[str]: Field name used as re-ranking input."""
        return self._rerank_field

    @property
    def query(self) -> str:
        """str: Query text used for re-ranking."""
        return self._query

    def rerank(
        self,
        query_results: list[list[Doc]],
        topn: int = 10,
        *,
        fields: list[FieldSchema | VectorSchema] | None = None,  # noqa: ARG002
    ) -> DocList:
        """Re-rank documents with the AssetFeed rerank API.

        Args:
            query_results: Per-sub-query lists of retrieved documents; they are
                deduplicated by ID and re-ranked together.
            topn: Maximum number of documents to return.
            fields: Unused; present for interface compatibility.

        Returns:
            Re-ranked documents (up to ``topn``) whose ``score`` is the
            relevance score from the API.

        Raises:
            ValueError: If no document has text in ``rerank_field``.
            RuntimeError: If the API call fails.
        """
        if not query_results:
            return []

        # Accept both dict (legacy) and list formats
        if isinstance(query_results, dict):
            query_results = list(query_results.values())

        id_to_doc: dict[str, Doc] = {}
        doc_ids: list[str] = []
        contents: list[str] = []

        for query_result in query_results:
            for doc in query_result:
                if doc.id in id_to_doc:
                    continue
                field_value = doc.field(self.rerank_field)
                rank_content = str(field_value).strip() if field_value else ""
                if not rank_content:
                    continue
                id_to_doc[doc.id] = doc
                doc_ids.append(doc.id)
                contents.append(rank_content)

        if not contents:
            raise ValueError("No documents to rerank")

        # The API takes at most 100 documents per request; keep the first 100 retrieved.
        contents = contents[:_MAX_DOCUMENTS]
        items = self._call_rerank_api(
            query=self.query, documents=contents, top_n=min(topn, len(contents))
        )
        return [
            id_to_doc[doc_ids[item["index"]]]._replace(score=item["relevance_score"])
            for item in items
        ]
