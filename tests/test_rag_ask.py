from datetime import date

import numpy as np
import pytest

from legal_assistant256.RAG import ask
from legal_assistant256.RAG.chunk import chunk_article
from legal_assistant256.RAG.parse import Article
from legal_assistant256.RAG.retrieve import HybridRetriever
from legal_assistant256.settings import Settings


def build_retriever(query_vector=(1.0, 0.0)):
    article = Article(
        id="LEGIARTI123",
        num="L221-18",
        code_title="Code de la consommation",
        code_id="LEGITEXT1",
        path=["Livre II"],
        state="VIGUEUR",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        text="Le consommateur dispose d'un délai de quatorze jours.",
    )
    chunk = chunk_article(article)[0]
    return HybridRetriever(
        [chunk],
        np.array([[1.0, 0.0]]),
        encode_query=lambda _: np.asarray(query_vector),
        min_similarity=0.35,
    )


def settings():
    return Settings(llm_model="test-model", _env_file=None)


def test_no_source_returns_fixed_fallback_without_calling_llm(monkeypatch):
    def fail_if_called(**_):
        raise AssertionError("LLM should not be called without a reliable source")

    monkeypatch.setattr(ask, "complete_structured", fail_if_called)

    response = ask.ask_question(
        "question sans rapport", build_retriever((0.0, 1.0)), None, settings()
    )

    assert "aucune source juridique suffisamment fiable" in response.answer
    assert ask.DISCLAIMER in response.answer
    assert response.sources == []
    assert response.llm_metadata is None


def test_answer_citations_are_rendered_from_retrieved_article_ids(monkeypatch):
    def complete(**kwargs):
        assert kwargs["schema"] is ask.GroundedAnswer
        assert "LEGIARTI123" in kwargs["user"]
        return (
            ask.GroundedAnswer(
                answerable=True,
                claims=[
                    ask.GroundedClaim(
                        text="Le délai est de quatorze jours.",
                        source_ids=["LEGIARTI123"],
                    )
                ],
            ),
            {"attempts": 1},
        )

    monkeypatch.setattr(ask, "complete_structured", complete)

    response = ask.ask_question(
        "Quel est le délai de rétractation ?",
        build_retriever(),
        None,
        settings(),
    )

    assert "Code de la consommation, art. L221-18" in response.answer
    assert "LEGIARTI123" not in response.answer
    assert ask.DISCLAIMER in response.answer
    assert response.prompt_version == "ask-v1"
    assert response.llm_metadata == {"attempts": 1}


def test_model_cannot_cite_an_article_that_was_not_retrieved(monkeypatch):
    monkeypatch.setattr(
        ask,
        "complete_structured",
        lambda **_: (
            ask.GroundedAnswer(
                answerable=True,
                claims=[ask.GroundedClaim(text="Affirmation.", source_ids=["LEGIARTI999"])],
            ),
            {},
        ),
    )

    with pytest.raises(ValueError, match="was not retrieved"):
        ask.ask_question(
            "Quel est le délai ?",
            build_retriever(),
            None,
            settings(),
        )


def test_model_can_decline_when_retrieved_sources_are_insufficient(monkeypatch):
    monkeypatch.setattr(
        ask,
        "complete_structured",
        lambda **_: (ask.GroundedAnswer(answerable=False), {}),
    )

    response = ask.ask_question(
        "Question plus précise que les sources.", build_retriever(), None, settings()
    )

    assert response.answer.startswith(ask.INSUFFICIENT_SOURCE_MESSAGE)
    assert ask.DISCLAIMER in response.answer
