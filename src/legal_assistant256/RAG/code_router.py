import json
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .embeddings import OllamaEmbeddings
from .retrieve import (
    DEFAULT_EMBEDDING_MODEL,
    DenseRetriever,
    _fingerprint,
    _load_cached_vectors,
    _save_cached_vectors,
    load_retriever,
)


class CodeProfile(BaseModel):
    code_id: str = Field(pattern=r"^LEGITEXT\d+$")
    code_title: str = Field(min_length=1)
    chunk_file: str = Field(min_length=1)
    chunk_count: int = Field(gt=0)
    profile_text: str = Field(min_length=1)


@dataclass(frozen=True)
class CodeRoute:
    code_id: str
    code_title: str
    similarity: float | None


class CodeRouter:
    def __init__(
        self,
        profiles: list[CodeProfile],
        profile_vectors: np.ndarray,
        encode_query: Callable[[str], Sequence[float] | np.ndarray],
        chunks_dir: Path,
        index_dir: Path,
        model_name: str,
        base_url: str,
        timeout_s: float,
        api_key: str | None,
        min_similarity: float,
    ) -> None:
        vectors = np.asarray(profile_vectors, dtype=np.float32)
        if not profiles:
            raise ValueError("The code router requires at least one code profile")
        if vectors.ndim != 2 or vectors.shape[0] != len(profiles) or vectors.shape[1] == 0:
            raise ValueError("Code-profile embedding rows must match the profile count")
        if not np.isfinite(vectors).all():
            raise ValueError("Code-profile embeddings must contain only finite values")
        if not -1 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between -1 and 1")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Code-profile embeddings must not be zero vectors")
        if len({profile.code_id for profile in profiles}) != len(profiles):
            raise ValueError("The code manifest contains duplicate code IDs")

        self.profiles = tuple(profiles)
        self._profile_by_id = {profile.code_id: profile for profile in profiles}
        self._profile_by_title: dict[str, list[CodeProfile]] = {}
        for profile in profiles:
            if profile.chunk_file != f"{profile.code_id}.jsonl":
                raise ValueError(f"Unexpected per-code chunk path: {profile.chunk_file!r}")
            self._profile_by_title.setdefault(profile.code_title, []).append(profile)
        self._vectors = vectors / norms[:, np.newaxis]
        self._encode_query = encode_query
        self._chunks_dir = chunks_dir
        self._index_dir = index_dir
        self._model_name = model_name
        self._base_url = base_url
        self._timeout_s = timeout_s
        self._api_key = api_key
        self._min_similarity = min_similarity
        self._cached_code_id: str | None = None
        self._cached_retriever: DenseRetriever | None = None
        self._lock = threading.Lock()

    def route(self, query: str) -> CodeRoute:
        if not query.strip():
            raise ValueError("Query must not be empty")
        return self.route_embedded(query, self._encode_query(query))

    def route_embedded(
        self,
        query: str,
        embedding: Sequence[float] | np.ndarray,
    ) -> CodeRoute:
        if not query.strip():
            raise ValueError("Query must not be empty")
        query_vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if query_vector.shape[0] != self._vectors.shape[1]:
            raise ValueError("Query embedding dimension does not match code profiles")
        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding must contain only finite values")
        norm = np.linalg.norm(query_vector)
        if norm == 0:
            raise ValueError("Query embedding must not be a zero vector")
        similarities = self._vectors @ (query_vector / norm)
        normalized_query = query.casefold()
        explicit_matches = [
            index
            for index, profile in enumerate(self.profiles)
            if re.search(
                rf"(?<!\w){re.escape(profile.code_title.casefold())}(?!\w)",
                normalized_query,
            )
        ]
        if explicit_matches:
            longest_title = max(len(self.profiles[index].code_title) for index in explicit_matches)
            candidates = [
                index
                for index in explicit_matches
                if len(self.profiles[index].code_title) == longest_title
            ]
        else:
            candidates = range(len(self.profiles))
        selected = min(
            candidates,
            key=lambda index: (
                -similarities[index],
                self.profiles[index].code_id,
            ),
        )
        profile = self.profiles[selected]
        return CodeRoute(profile.code_id, profile.code_title, float(similarities[selected]))

    def route_by_title(self, code_title: str) -> CodeRoute:
        matches = self._profile_by_title.get(code_title, [])
        if not matches:
            raise ValueError(f"No indexed code has the title {code_title!r}")
        if len(matches) > 1:
            raise ValueError(f"Code title {code_title!r} is ambiguous; use its code ID")
        profile = matches[0]
        return CodeRoute(profile.code_id, profile.code_title, None)

    def select(
        self,
        query: str,
        code_title: str | None = None,
    ) -> tuple[CodeRoute, DenseRetriever]:
        route = self.route(query) if code_title is None else self.route_by_title(code_title)
        with self._lock:
            if route.code_id != self._cached_code_id:
                self._cached_retriever = load_code_retriever(
                    route,
                    self._chunks_dir,
                    self._index_dir,
                    model_name=self._model_name,
                    base_url=self._base_url,
                    timeout_s=self._timeout_s,
                    api_key=self._api_key,
                    min_similarity=self._min_similarity,
                )
                self._cached_code_id = route.code_id
            if self._cached_retriever is None:
                raise RuntimeError(f"No retriever loaded for code {route.code_id}")
            return route, self._cached_retriever


def load_code_router(
    manifest_path: Path,
    profile_index_path: Path,
    chunks_dir: Path,
    index_dir: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    base_url: str = "http://localhost:11434",
    timeout_s: float = 120.0,
    api_key: str | None = None,
    min_similarity: float = 0.35,
) -> CodeRouter:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("codes"), list):
        raise ValueError(f"Invalid per-code manifest: {manifest_path}")
    profiles = [CodeProfile.model_validate(row) for row in manifest["codes"]]
    if not profiles:
        raise ValueError(f"No searchable codes in manifest: {manifest_path}")

    model = OllamaEmbeddings(base_url, model_name, timeout_s, api_key)
    model_digest = model.model_digest()
    fingerprint = _fingerprint(manifest_path)
    vectors = _load_cached_vectors(
        profile_index_path,
        fingerprint,
        model_name,
        model_digest,
    )
    if vectors is None:
        vectors = model.embed([profile.profile_text for profile in profiles])
        if vectors.ndim != 2 or vectors.shape[0] != len(profiles):
            raise ValueError("Embedding model returned an invalid code-profile index shape")
        _save_cached_vectors(
            profile_index_path,
            vectors,
            fingerprint,
            model_name,
            model_digest,
        )

    return CodeRouter(
        profiles,
        vectors,
        model.embed_query,
        chunks_dir,
        index_dir,
        model_name,
        base_url,
        timeout_s,
        api_key,
        min_similarity,
    )


def load_code_retriever(
    route: CodeRoute,
    chunks_dir: Path,
    index_dir: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    base_url: str = "http://localhost:11434",
    timeout_s: float = 120.0,
    api_key: str | None = None,
    min_similarity: float = 0.35,
) -> DenseRetriever:
    if not route.code_id.startswith("LEGITEXT") or not route.code_id[8:].isdigit():
        raise ValueError(f"Invalid DILA code ID: {route.code_id!r}")
    chunks_path = chunks_dir / f"{route.code_id}.jsonl"
    return load_retriever(
        chunks_path,
        index_dir / f"{route.code_id}.npz",
        model_name=model_name,
        base_url=base_url,
        timeout_s=timeout_s,
        api_key=api_key,
        min_similarity=min_similarity,
    )
