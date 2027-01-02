from datetime import date

import numpy as np
import pytest

from legal_assistant256.RAG.chunk import chunk_article
from legal_assistant256.RAG.parse import Article
from legal_assistant256.RAG.retrieve import (
    DenseRetriever,
    _load_cached_vectors,
    _save_cached_vectors,
)


def make_chunk(
    article_id: str,
    number: str,
    text: str,
    *,
    code_title: str = "Code de la consommation",
    valid_from: date = date(2020, 1, 1),
    valid_to: date | None = None,
):
    article = Article(
        id=article_id,
        num=number,
        code_title=code_title,
        code_id="LEGITEXT1",
        path=["Livre I"],
        state="VIGUEUR",
        valid_from=valid_from,
        valid_to=valid_to,
        text=text,
    )
    return chunk_article(article)[0]


def test_dense_ranking_ignores_lexical_match_when_dense_scores_tie():
    chunks = [
        make_chunk("LEGIARTI1", "L111-1", "Règles générales de livraison."),
        make_chunk("LEGIARTI2", "L221-18", "Délai de rétractation de quatorze jours."),
    ]
    retriever = DenseRetriever(
        chunks,
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        encode_query=lambda _: np.array([1.0, 0.0]),
    )

    (hit,) = retriever.retrieve("rétractation", top_k=1)

    assert hit.chunk.article_id == "LEGIARTI1"
    assert hit.citation == "Code de la consommation, art. L111-1"


def test_retrieval_filters_by_code_and_effective_date():
    chunks = [
        make_chunk("LEGIARTI1", "L111-1", "Délai de livraison."),
        make_chunk(
            "LEGIARTI2",
            "L221-18",
            "Délai de rétractation.",
            code_title="Code civil",
        ),
        make_chunk(
            "LEGIARTI3",
            "L221-19",
            "Délai ancien de rétractation.",
            valid_to=date(2023, 12, 31),
        ),
        make_chunk(
            "LEGIARTI4",
            "L221-20",
            "Délai futur de rétractation.",
            valid_from=date(2025, 1, 1),
        ),
    ]
    retriever = DenseRetriever(
        chunks,
        np.tile([1.0, 0.0], (len(chunks), 1)),
        encode_query=lambda _: np.array([1.0, 0.0]),
        min_similarity=0.5,
    )

    hits = retriever.retrieve(
        "délai",
        code_title="Code de la consommation",
        as_of=date(2024, 6, 1),
    )

    assert [hit.chunk.article_id for hit in hits] == ["LEGIARTI1"]


def test_retrieval_searches_all_indexed_codes_when_code_filter_is_omitted():
    chunks = [
        make_chunk("LEGIARTI1", "L111-1", "Règles générales de livraison."),
        make_chunk(
            "LEGIARTI2",
            "L221-18",
            "Délai de rétractation.",
            code_title="Code civil",
        ),
    ]
    retriever = DenseRetriever(
        chunks,
        np.tile([1.0, 0.0], (len(chunks), 1)),
        encode_query=lambda _: np.array([1.0, 0.0]),
    )

    hits = retriever.retrieve("rétractation")

    assert {hit.chunk.code_title for hit in hits} == {
        "Code de la consommation",
        "Code civil",
    }


def test_retrieval_abstains_below_the_similarity_threshold():
    chunk = make_chunk("LEGIARTI1", "L221-18", "Délai de rétractation.")
    retriever = DenseRetriever(
        [chunk],
        np.array([[1.0, 0.0]]),
        encode_query=lambda _: np.array([0.0, 1.0]),
        min_similarity=0.35,
    )

    assert retriever.retrieve("question sans rapport") == []


def test_invalid_query_and_embedding_dimensions_are_rejected():
    chunk = make_chunk("LEGIARTI1", "L221-18", "Délai de rétractation.")
    retriever = DenseRetriever(
        [chunk],
        np.array([[1.0, 0.0]]),
        encode_query=lambda _: np.array([1.0]),
    )

    with pytest.raises(ValueError, match="Query must not be empty"):
        retriever.retrieve(" ")
    with pytest.raises(ValueError, match="dimension does not match"):
        retriever.retrieve("rétractation")


def test_embedding_cache_is_invalidated_by_corpus_or_model_digest(tmp_path):
    index_path = tmp_path / "vectors.npz"
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    _save_cached_vectors(index_path, vectors, "corpus-hash", "model", "digest-1")

    cached = _load_cached_vectors(index_path, "corpus-hash", "model", "digest-1")

    np.testing.assert_array_equal(cached, vectors)
    assert _load_cached_vectors(index_path, "changed-hash", "model", "digest-1") is None
    assert _load_cached_vectors(index_path, "corpus-hash", "model", "digest-2") is None
