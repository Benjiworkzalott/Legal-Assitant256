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


class HybridRetriever:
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
        self.bm25 = BM25Index(chunks)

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

        lexical_scores = self.bm25.scores(query, eligible)
        dense_order = sorted(eligible, key=lambda i: (-similarities[i], self.chunks[i].id))
        lexical_order = sorted(
            (i for i in eligible if lexical_scores[i] > 0),
            key=lambda i: (-lexical_scores[i], self.chunks[i].id),
        )

        fused_scores: dict[int, float] = {}
        for rank, index in enumerate(dense_order, start=1):
            fused_scores[index] = 1 / (60 + rank)
        for rank, index in enumerate(lexical_order, start=1):
            fused_scores[index] = fused_scores.get(index, 0) + 1 / (60 + rank)

        ranked = sorted(
            eligible,
            key=lambda i: (
                -fused_scores[i],
                -similarities[i],
                self.chunks[i].id,
            ),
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
                    score=fused_scores[index],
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
) -> HybridRetriever:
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

    return HybridRetriever(
        chunks,
        vectors,
        encode_query,
        min_similarity,
        embedding_model=model_name,
        embedding_digest=model_digest,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build/reuse the local legal RAG index")
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument(
        "--index", type=Path, default=Path("data/processed/consommation_vectors.npz")
    )
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--base-url", default="http://localhost:11434")
    args = parser.parse_args()
    retriever = load_retriever(
        args.chunks,
        args.index,
        model_name=args.model,
        base_url=args.base_url,
    )
    print(
        f"Indexed {len(retriever.chunks)} chunks with {retriever.embedding_model}"
        f"@{retriever.embedding_digest}"
    )


if __name__ == "__main__":
    main()
