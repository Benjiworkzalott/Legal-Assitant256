import json
from collections.abc import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np


def _ollama_root(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Ollama embedding URL must be an absolute HTTP(S) URL")
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


class OllamaEmbeddings:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120.0,
        api_key: str | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("Embedding model must not be empty")
        if timeout_s <= 0:
            raise ValueError("Embedding timeout must be greater than zero")
        self.base_url = _ollama_root(base_url)
        self.model = model
        self.timeout_s = timeout_s
        self.api_key = api_key

    def _request_json(self, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers=headers,
            method="POST" if body is not None else "GET",
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.code} for {request.method} {path}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(
                f"Could not reach the Ollama embedding endpoint: {exc.reason}"
            ) from exc
        if not isinstance(result, dict):
            raise ValueError(f"Ollama returned an invalid JSON object for {path}")
        return result

    def model_digest(self) -> str:
        response = self._request_json("/api/tags")
        models = response.get("models")
        if not isinstance(models, list):
            raise ValueError("Ollama /api/tags response has no models list")

        model_base = self.model.split(":", maxsplit=1)[0]
        for item in models:
            if not isinstance(item, dict):
                continue
            name = item.get("name", "")
            if name == self.model or name.split(":", maxsplit=1)[0] == model_base:
                digest = item.get("digest")
                if not isinstance(digest, str) or not digest:
                    raise ValueError(f"Ollama did not return a digest for {self.model}")
                return digest
        raise ValueError(
            f"Ollama embedding model {self.model!r} is not installed on {self.base_url}"
        )

    def embed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not texts:
            raise ValueError("At least one text is required for embedding")
        if any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs must not be empty")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            try:
                response = self._request_json(
                    "/api/embed",
                    {"model": self.model, "input": batch},
                )
            except RuntimeError as exc:
                end = start + len(batch)
                raise RuntimeError(f"Embedding inputs {start}:{end} failed: {exc}") from exc
            embeddings = response.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise ValueError(
                    "Ollama returned an embedding count that does not match the input batch"
                )
            for embedding in embeddings:
                if not isinstance(embedding, list):
                    raise ValueError("Ollama returned an invalid embedding vector")
                vectors.append(embedding)

        try:
            result = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("Ollama returned non-numeric embedding values") from exc
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError("Ollama returned malformed or non-finite embeddings")
        return result

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query], batch_size=1)[0]
