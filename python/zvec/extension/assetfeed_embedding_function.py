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

from functools import lru_cache
from typing import Optional

from ..common.constants import TEXT, DenseVectorType
from .assetfeed_function import AssetFeedFunctionBase
from .embedding_function import DenseEmbeddingFunction


class AssetFeedDenseEmbedding(AssetFeedFunctionBase, DenseEmbeddingFunction[TEXT]):
    """Dense text embedding function using the AssetFeed embeddings API.

    Calls ``assetfeed/assetfeed-embed-v1`` through the AssetFeed models API
    (https://assetfeed.com/models/embeddings). The model returns 1024, 512 or
    256 dimensions. Queries are truncated at 512 tokens and documents at
    1024 tokens.

    Args:
        model (str, optional): AssetFeed embedding model identifier.
            Defaults to ``"assetfeed/assetfeed-embed-v1"``.
        dimension (int, optional): Output dimension: 1024, 512 or 256.
            Defaults to 1024.
        api_key (Optional[str], optional): AssetFeed API key. If ``None``,
            reads the ``ASSETFEED_API_KEY`` environment variable.
            Keys: https://assetfeed.com/api-keys
        input_type (Optional[str], optional): ``"query"`` or ``"document"``.
            Use ``"query"`` for search queries and ``"document"`` for the
            texts being searched. Defaults to ``None``.
        timeout (int, optional): HTTP request timeout in seconds. Defaults to 60.

    Attributes:
        dimension (int): The embedding vector dimension.
        model (str): The model name being used.
        input_type (Optional[str]): The input type sent with each request.

    Raises:
        ValueError: If the API key is missing, ``dimension`` or ``input_type``
            is invalid, input is empty, or the API response is malformed.
        TypeError: If input to ``embed()`` is not a string.
        RuntimeError: If the request fails or the API returns an error status.

    Examples:
        >>> from zvec.extension import AssetFeedDenseEmbedding
        >>>
        >>> query_emb = AssetFeedDenseEmbedding(input_type="query")
        >>> doc_emb = AssetFeedDenseEmbedding(input_type="document", dimension=512)
        >>> len(doc_emb.embed("Quarterly earnings report"))
        512

    See Also:
        - ``AssetFeedReRanker``: Re-ranker from the same API.
        - ``OpenAIDenseEmbedding``: Alternative using the OpenAI API.
    """

    _VALID_DIMENSIONS = (1024, 512, 256)
    _VALID_INPUT_TYPES = ("query", "document")

    def __init__(
        self,
        model: str = "assetfeed/assetfeed-embed-v1",
        dimension: int = 1024,
        api_key: Optional[str] = None,
        input_type: Optional[str] = None,
        timeout: int = 60,
    ):
        AssetFeedFunctionBase.__init__(
            self, model=model, api_key=api_key, timeout=timeout
        )
        if dimension not in self._VALID_DIMENSIONS:
            raise ValueError(
                f"Invalid dimension {dimension}. "
                f"Valid dimensions: {', '.join(map(str, self._VALID_DIMENSIONS))}"
            )
        if input_type is not None and input_type not in self._VALID_INPUT_TYPES:
            raise ValueError(
                f"Invalid input_type '{input_type}'. "
                f"Valid values: {', '.join(self._VALID_INPUT_TYPES)}"
            )
        self._dimension = dimension
        self._input_type = input_type

    @property
    def dimension(self) -> int:
        """int: The dimensionality of the embedding vector."""
        return self._dimension

    @property
    def input_type(self) -> Optional[str]:
        """Optional[str]: The input type sent with each request."""
        return self._input_type

    def __call__(self, input: TEXT) -> DenseVectorType:
        """Make the embedding function callable."""
        return self.embed(input)

    @lru_cache(maxsize=10)
    def embed(self, input: TEXT) -> DenseVectorType:
        """Generate a dense embedding vector for the input text.

        Results are cached (LRU, maxsize=10) to avoid repeated API calls.

        Args:
            input (TEXT): Input text. Must be non-empty after stripping.

        Returns:
            DenseVectorType: A list of floats of length ``self.dimension``.

        Raises:
            TypeError: If ``input`` is not a string.
            ValueError: If input is empty or the response is malformed.
            RuntimeError: If the request fails.
        """
        if not isinstance(input, TEXT):
            raise TypeError(f"Expected 'input' to be str, got {type(input).__name__}")

        input = input.strip()
        if not input:
            raise ValueError("Input text cannot be empty or whitespace only")

        vector = self._call_text_embedding_api(
            input=input, dimension=self._dimension, input_type=self._input_type
        )
        if len(vector) != self.dimension:
            raise ValueError(
                f"Dimension mismatch: expected {self.dimension}, got {len(vector)}"
            )
        return vector
