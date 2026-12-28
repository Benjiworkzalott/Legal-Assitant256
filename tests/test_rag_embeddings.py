import io
import json
from urllib.error import HTTPError
from urllib.request import Request

import numpy as np
import pytest

from legal_assistant256.RAG.embeddings import OllamaEmbeddings


class FakeResponse:
    def __init__(self, value):
        self.payload = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self, *_):
        return self.payload


def test_model_digest_matches_tagged_ollama_model(monkeypatch):
    seen = []

    def fake_urlopen(request: Request, timeout: float):
        seen.append((request.full_url, timeout))
        return FakeResponse(
            {
                "models": [
                    {"name": "gpt-oss:latest", "digest": "chat-digest"},
                    {"name": "bge-m3:latest", "digest": "embedding-digest"},
                ]
            }
        )

    monkeypatch.setattr("legal_assistant256.RAG.embeddings.urlopen", fake_urlopen)
    embedder = OllamaEmbeddings("http://ollama.example:11434/v1", "bge-m3")

    assert embedder.base_url == "http://ollama.example:11434"
    assert embedder.model_digest() == "embedding-digest"
    assert seen == [("http://ollama.example:11434/api/tags", 120.0)]


def test_embed_batches_inputs_and_checks_response_dimensions(monkeypatch):
    batches = []

    def fake_urlopen(request: Request, timeout: float):
        payload = json.loads(request.data)
        batches.append(payload["input"])
        return FakeResponse({"embeddings": [[1.0, 0.0] for _ in payload["input"]]})

    monkeypatch.setattr("legal_assistant256.RAG.embeddings.urlopen", fake_urlopen)
    embedder = OllamaEmbeddings("http://localhost:11434", "bge-m3")

    vectors = embedder.embed(["one", "two", "three"], batch_size=2)

    assert batches == [["one", "two"], ["three"]]
    assert vectors.shape == (3, 2)
    np.testing.assert_array_equal(vectors[0], [1.0, 0.0])


def test_missing_model_and_malformed_embedding_responses_are_reported(monkeypatch):
    monkeypatch.setattr(
        "legal_assistant256.RAG.embeddings.urlopen",
        lambda *_args, **_kwargs: FakeResponse({"models": []}),
    )
    embedder = OllamaEmbeddings("http://localhost:11434", "bge-m3")
    with pytest.raises(ValueError, match="not installed"):
        embedder.model_digest()

    monkeypatch.setattr(
        "legal_assistant256.RAG.embeddings.urlopen",
        lambda *_args, **_kwargs: FakeResponse({"embeddings": []}),
    )
    with pytest.raises(ValueError, match="count"):
        embedder.embed(["question"])


def test_http_errors_include_status_and_endpoint(monkeypatch):
    def fail(*_args, **_kwargs):
        raise HTTPError("http://localhost:11434/api/tags", 503, "unavailable", {}, io.BytesIO())

    monkeypatch.setattr("legal_assistant256.RAG.embeddings.urlopen", fail)
    embedder = OllamaEmbeddings("http://localhost:11434", "bge-m3")

    with pytest.raises(RuntimeError, match="HTTP 503.*GET /api/tags"):
        embedder.model_digest()


def test_invalid_embedding_url_is_rejected():
    with pytest.raises(ValueError, match="absolute HTTP"):
        OllamaEmbeddings("localhost:11434", "bge-m3")
