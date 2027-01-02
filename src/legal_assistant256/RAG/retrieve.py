import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .chunk import Chunk

DEFAULT_EMBEDDING_MODEL = "bge-m3"
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    similarity: float
    score: float

    @property
    def citation(self) -> str:
        article = (
            f"article {self.chunk.num}"
            if self.chunk.num.lower() == "liminaire"
            else f"art. {self.chunk.num}"
        )
        return f"{self.chunk.code_title}, {article}"


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN.findall(normalized)


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._tokens = [tokenize(chunk.embed_text) for chunk in chunks]
        self._term_counts = [Counter(tokens) for tokens in self._tokens]
        self._doc_lengths = [len(tokens) for tokens in self._tokens]
        self._average_doc_length = sum(self._doc_lengths) / len(self._doc_lengths)
        document_frequency = Counter(token for tokens in self._tokens for token in set(tokens))
        self._idf = {
            token: math.log1p((len(chunks) - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }

    def scores(self, query: str, eligible: Sequence[int] | None = None) -> list[float]:
        scores = [0.0] * len(self.chunks)
        query_tokens = tokenize(query)
        indices = range(len(self.chunks)) if eligible is None else eligible
        k1, b = 1.5, 0.75
        for index in indices:
            length = self._doc_lengths[index]
            for token in query_tokens:
                frequency = self._term_counts[index][token]
                if frequency == 0 or token not in self._idf:
                    continue
                denominator = frequency + k1 * (1 - b + b * length / self._average_doc_length)
                scores[index] += self._idf[token] * (frequency * (k1 + 1) / denominator)
        return scores


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as source:
        return [Chunk.model_validate_json(line) for line in source if line.strip()]


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_cached_vectors(
    index_path: Path,
    fingerprint: str,
    model_name: str,
    model_digest: str,
) -> np.ndarray | None:
    if not index_path.exists():
        return None
    with np.load(index_path, allow_pickle=False) as cache:
        if not {"vectors", "fingerprint", "model_name", "model_digest"} <= set(cache.files):
            return None
        if (
            str(cache["fingerprint"].item()) != fingerprint
            or str(cache["model_name"].item()) != model_name
            or str(cache["model_digest"].item()) != model_digest
        ):
            return None
        return np.asarray(cache["vectors"], dtype=np.float32)


def _save_cached_vectors(
    index_path: Path,
    vectors: np.ndarray,
    fingerprint: str,
    model_name: str,
    model_digest: str,
) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_name(f"{index_path.stem}.tmp.npz")
    with temporary_path.open("wb") as output:
        np.savez_compressed(
            output,
            vectors=vectors,
            fingerprint=np.asarray(fingerprint),
            model_name=np.asarray(model_name),
            model_digest=np.asarray(model_digest),
        )
    temporary_path.replace(index_path)


class DenseRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        encode_query: Callable[[str], Sequence[float] | np.ndarray],
        min_similarity: float = 0.35,
        embedding_model: str | None = None,
        embedding_digest: str | None = None,
    ) -> None:
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedding rows must match the number of chunks")
        if not chunks or vectors.shape[1] == 0:
            raise ValueError("The retriever requires non-empty chunks and embeddings")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain only finite values")
        if not -1 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between -1 and 1")

        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Chunk embeddings must not be zero vectors")

        self.chunks = list(chunks)
        self.embeddings = vectors / norms[:, np.newaxis]
        self.encode_query = encode_query
        self.min_similarity = min_similarity
        self.embedding_model = embedding_model
        self.embedding_digest = embedding_digest

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        code_title: str | None = None,
        as_of: date | None = None,
    ) -> list[SearchHit]:
        if not query.strip():
            raise ValueError("Query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        effective_date = as_of or date.today()
        eligible = [
            index
            for index, chunk in enumerate(self.chunks)
            if (code_title is None or chunk.code_title == code_title)
            and chunk.valid_from <= effective_date
            and (chunk.valid_to is None or chunk.valid_to >= effective_date)
        ]
        if not eligible:
            return []

        query_vector = np.asarray(self.encode_query(query), dtype=np.float32).reshape(-1)
        if query_vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension does not match the index")
        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding must contain only finite values")
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            raise ValueError("Query embedding must not be a zero vector")
        similarities = self.embeddings @ (query_vector / query_norm)

        ranked = sorted(
            eligible,
            key=lambda i: (-similarities[i], self.chunks[i].id),
        )
        hits: list[SearchHit] = []
        for index in ranked:
            chunk = self.chunks[index]
            similarity = float(similarities[index])
            if similarity < self.min_similarity:
                continue
            hits.append(
                SearchHit(
                    chunk=chunk,
                    similarity=similarity,
                    score=similarity,
                )
            )
            if len(hits) == top_k:
                break
        return hits


def load_retriever(
    chunks_path: Path,
    index_path: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    base_url: str = "http://localhost:11434",
    timeout_s: float = 120.0,
    api_key: str | None = None,
    min_similarity: float = 0.35,
    batch_size: int = 32,
) -> DenseRetriever:
    from .embeddings import OllamaEmbeddings

    chunks = load_chunks(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    fingerprint = _fingerprint(chunks_path)
    model = OllamaEmbeddings(base_url, model_name, timeout_s, api_key)
    model_digest = model.model_digest()
    vectors = _load_cached_vectors(index_path, fingerprint, model_name, model_digest)
    if vectors is None:
        vectors = model.embed([chunk.embed_text for chunk in chunks], batch_size=batch_size)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedding model returned an invalid index shape")
        _save_cached_vectors(index_path, vectors, fingerprint, model_name, model_digest)

    def encode_query(query: str) -> np.ndarray:
        return model.embed_query(query)

    return DenseRetriever(
        chunks,
        vectors,
        encode_query,
        min_similarity,
        embedding_model=model_name,
        embedding_digest=model_digest,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Build/reuse per-code legal RAG indexes with Ollama"
    )
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--code", help="Build one index using its exact DILA code title")
    targets.add_argument("--all", action="store_true", help="Build indexes for every code")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/all_codes_manifest.json")
    )
    parser.add_argument(
        "--code-chunks-dir", type=Path, default=Path("data/processed/all_codes_by_code")
    )
    parser.add_argument("--index-dir", type=Path, default=Path("data/processed/all_codes_vectors"))
    parser.add_argument(
        "--profile-index",
        type=Path,
        default=Path("data/processed/all_codes_profile_vectors.npz"),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args()

    from ..settings import get_settings
    from .code_router import CodeRoute, load_code_retriever, load_code_router

    settings = get_settings()
    embedding_api_key = (
        settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
    )
    model_name = args.model or settings.embedding_model or DEFAULT_EMBEDDING_MODEL
    base_url = args.base_url or settings.embedding_base_url or settings.llm_base_url
    router = load_code_router(
        args.manifest,
        args.profile_index,
        args.code_chunks_dir,
        args.index_dir,
        model_name=model_name,
        base_url=base_url,
        timeout_s=settings.embedding_timeout_s,
        api_key=embedding_api_key,
    )
    if args.code:
        routes = [router.route_by_title(args.code)]
    else:
        routes = [
            CodeRoute(profile.code_id, profile.code_title, None) for profile in router.profiles
        ]
    for route in routes:
        retriever = load_code_retriever(
            route,
            args.code_chunks_dir,
            args.index_dir,
            model_name=model_name,
            base_url=base_url,
            timeout_s=settings.embedding_timeout_s,
            api_key=embedding_api_key,
        )
        print(
            f"Indexed {len(retriever.chunks)} chunks for {route.code_title}"
            f" with {retriever.embedding_model}@{retriever.embedding_digest}"
        )


if __name__ == "__main__":
    main()
