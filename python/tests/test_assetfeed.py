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

import io
import json
import os
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
from zvec import Doc
from zvec.extension import AssetFeedDenseEmbedding, AssetFeedReRanker

URLOPEN = "zvec.extension.assetfeed_function.urllib.request.urlopen"


def _response(body: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(body).encode()
    resp.__enter__.return_value = resp
    return resp


class TestAssetFeedDenseEmbedding:
    def test_init_without_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="AssetFeed API key is required"):
                AssetFeedDenseEmbedding()

    @patch.dict(os.environ, {"ASSETFEED_API_KEY": "env_key"})
    def test_init_with_env_api_key(self):
        emb = AssetFeedDenseEmbedding()
        assert emb._api_key == "env_key"
        assert emb.model == "assetfeed/assetfeed-embed-v1"
        assert emb.dimension == 1024

    def test_invalid_dimension_and_input_type(self):
        with pytest.raises(ValueError, match="Invalid dimension"):
            AssetFeedDenseEmbedding(api_key="k", dimension=768)
        with pytest.raises(ValueError, match="Invalid input_type"):
            AssetFeedDenseEmbedding(api_key="k", input_type="passage")

    def test_embed_input_validation(self):
        emb = AssetFeedDenseEmbedding(api_key="k")
        with pytest.raises(TypeError):
            emb.embed(123)
        with pytest.raises(ValueError, match="empty"):
            emb.embed("   ")

    @patch(URLOPEN)
    def test_embed_success(self, mock_urlopen):
        mock_urlopen.return_value = _response({"data": [{"embedding": [0.1] * 256}]})
        emb = AssetFeedDenseEmbedding(api_key="k", dimension=256, input_type="query")
        assert len(emb.embed("hello af-success")) == 256

        request = mock_urlopen.call_args[0][0]
        assert request.full_url == "https://api.assetfeed.com/api/v1/models/embeddings"
        assert request.get_header("Authorization") == "Bearer k"
        assert json.loads(request.data) == {
            "model": "assetfeed/assetfeed-embed-v1",
            "input": ["hello af-success"],
            "dimensions": 256,
            "input_type": "query",
        }

    @patch(URLOPEN)
    def test_embed_dimension_mismatch(self, mock_urlopen):
        mock_urlopen.return_value = _response({"data": [{"embedding": [0.1] * 3}]})
        emb = AssetFeedDenseEmbedding(api_key="k")
        with pytest.raises(ValueError, match="Dimension mismatch"):
            emb.embed("af-mismatch")

    @patch(URLOPEN)
    def test_embed_malformed_response(self, mock_urlopen):
        mock_urlopen.return_value = _response({"data": []})
        emb = AssetFeedDenseEmbedding(api_key="k")
        with pytest.raises(ValueError, match="Failed to parse"):
            emb.embed("af-malformed")

    @patch(URLOPEN)
    def test_embed_http_error(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.HTTPError(
            "u", 402, "Payment Required", {}, io.BytesIO(b"")
        )
        emb = AssetFeedDenseEmbedding(api_key="secret-key")
        with pytest.raises(RuntimeError, match="not enough credits") as exc:
            emb.embed("af-http-error")
        assert "secret-key" not in str(exc.value)


class TestAssetFeedReRanker:
    def test_init_without_query(self):
        with pytest.raises(ValueError, match="Query is required"):
            AssetFeedReRanker(api_key="k")

    def test_init_without_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="AssetFeed API key is required"):
                AssetFeedReRanker(query="q")

    def test_properties(self):
        r = AssetFeedReRanker(query="q", rerank_field="content", api_key="k")
        assert r.query == "q"
        assert r.rerank_field == "content"
        assert r.model == "assetfeed/assetfeed-rerank-v1"

    def test_rerank_empty_and_no_valid_documents(self):
        r = AssetFeedReRanker(query="q", rerank_field="content", api_key="k")
        assert r.rerank([]) == []
        with pytest.raises(ValueError, match="No documents to rerank"):
            r.rerank([[Doc(id="1", fields={"content": "  "})]])

    @patch(URLOPEN)
    def test_rerank_success_and_dedup(self, mock_urlopen):
        mock_urlopen.return_value = _response(
            {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            }
        )
        r = AssetFeedReRanker(query="q", rerank_field="content", api_key="k")
        d1 = Doc(id="1", fields={"content": "one"})
        d2 = Doc(id="2", fields={"content": "two"})
        results = r.rerank([[d1, d2], [d1]], topn=2)

        assert [d.id for d in results] == ["2", "1"]
        assert [d.score for d in results] == [0.9, 0.2]
        request = mock_urlopen.call_args[0][0]
        assert request.full_url == "https://api.assetfeed.com/api/v1/models/rerank"
        assert json.loads(request.data) == {
            "model": "assetfeed/assetfeed-rerank-v1",
            "query": "q",
            "documents": ["one", "two"],
            "top_n": 2,
        }

    @patch(URLOPEN)
    def test_rerank_caps_documents_and_top_n(self, mock_urlopen):
        mock_urlopen.return_value = _response(
            {"results": [{"index": 99, "relevance_score": 0.5}]}
        )
        r = AssetFeedReRanker(query="q", rerank_field="content", api_key="k")
        docs = [Doc(id=str(i), fields={"content": f"doc {i}"}) for i in range(150)]
        results = r.rerank([docs], topn=500)

        body = json.loads(mock_urlopen.call_args[0][0].data)
        assert len(body["documents"]) == 100
        assert body["top_n"] == 100
        assert [d.id for d in results] == ["99"]

    @patch(URLOPEN)
    def test_rerank_malformed_response(self, mock_urlopen):
        mock_urlopen.return_value = _response({"oops": 1})
        r = AssetFeedReRanker(query="q", rerank_field="content", api_key="k")
        with pytest.raises(ValueError, match="missing 'results'"):
            r.rerank([[Doc(id="1", fields={"content": "one"})]])
