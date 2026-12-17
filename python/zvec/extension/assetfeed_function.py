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
import os
import urllib.error
import urllib.request
from typing import ClassVar, Optional

from ..common.constants import TEXT


class AssetFeedFunctionBase:
    """Base class for AssetFeed functions.

    Handles API-key lookup and the HTTP calls to the AssetFeed models API,
    using only the Python standard library.

    This class is not meant to be used directly. Use concrete implementations:
    - ``AssetFeedDenseEmbedding`` for dense embeddings
    - ``AssetFeedReRanker`` for re-ranking

    Args:
        model (str): AssetFeed model identifier.
        api_key (Optional[str]): AssetFeed API key.
        timeout (int): HTTP request timeout in seconds.
    """

    _BASE_URL: ClassVar[str] = "https://api.assetfeed.com/api/v1/models"

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        timeout: int = 60,
    ):
        """Initialize the base AssetFeed functionality.

        Raises:
            ValueError: If the API key is not provided and not in the environment.
        """
        self._model = model
        self._api_key = api_key or os.environ.get("ASSETFEED_API_KEY")
        self._timeout = timeout

        if not self._api_key:
            raise ValueError(
                "AssetFeed API key is required. Please provide 'api_key' parameter "
                "or set the 'ASSETFEED_API_KEY' environment variable. "
                "Get your key from: https://assetfeed.com/api-keys"
            )

    @property
    def model(self) -> str:
        """str: The AssetFeed model name currently in use."""
        return self._model

    def _post(self, path: str, payload: dict) -> dict:
        """POST a JSON payload to the AssetFeed models API.

        Raises:
            RuntimeError: If the request fails or the API returns an error status.
            ValueError: If the response is not a JSON object.
        """
        request = urllib.request.Request(
            f"{self._BASE_URL}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                # urllib's default user agent is rejected by the API gateway.
                "User-Agent": "zvec",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            hints = {
                401: "invalid API key",
                402: "not enough credits",
                429: "rate limit exceeded",
            }
            raise RuntimeError(
                f"Failed to call AssetFeed API: HTTP {e.code}"
                f"{' (' + hints[e.code] + ')' if e.code in hints else ''}"
            ) from e
        except (urllib.error.URLError, OSError) as e:
            raise RuntimeError(f"Failed to call AssetFeed API: {e!s}") from e

        if not isinstance(body, dict):
            raise ValueError("Invalid API response: expected a JSON object")
        return body

    def _call_text_embedding_api(
        self,
        input: TEXT,
        dimension: Optional[int] = None,
        input_type: Optional[str] = None,
    ) -> list:
        """Call the AssetFeed embeddings endpoint for a single text.

        Returns:
            list: Embedding vector as list of floats.
        """
        payload: dict = {"model": self.model, "input": [input]}
        if dimension is not None:
            payload["dimensions"] = dimension
        if input_type is not None:
            payload["input_type"] = input_type

        body = self._post("/embeddings", payload)
        try:
            vector = body["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as e:
            raise ValueError(f"Failed to parse API response: {e!s}") from e
        if not isinstance(vector, list):
            raise ValueError("Invalid API response: embedding is not a list of numbers")
        return vector

    def _call_rerank_api(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[dict]:
        """Call the AssetFeed rerank endpoint.

        Returns:
            list[dict]: Items with ``index`` and ``relevance_score``.
        """
        body = self._post(
            "/rerank",
            {
                "model": self.model,
                "query": query,
                "documents": documents,
                "top_n": top_n,
            },
        )
        results = body.get("results")
        if not isinstance(results, list):
            raise ValueError("Invalid API response: missing 'results' list")
        return results
