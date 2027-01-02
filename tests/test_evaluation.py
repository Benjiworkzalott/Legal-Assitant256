from datetime import date
from pathlib import Path

import numpy as np
import pytest
from evaluation import run as evaluation_run
from evaluation.metrics import retrieval_metrics, router_metrics
from evaluation.run import (
    GoldQuestion,
    QualityJudgement,
    evaluate_answer_quality,
    evaluate_bm25_retrieval,
    evaluate_retrieval,
    load_gold,
    validate_gold_sources,
)

from legal_assistant256.RAG.ask import AskResponse
from legal_assistant256.RAG.chunk import chunk_article
from legal_assistant256.RAG.parse import Article
from legal_assistant256.RAG.retrieve import DenseRetriever
from legal_assistant256.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_retrieval_metrics_compute_recall_and_mrr_at_k():
    metrics = retrieval_metrics(
        expected=[{"article-a"}, {"article-b", "article-c"}],
        retrieved=[["article-a", "other"], ["other", "article-c", "article-b"]],
        k_values=(1, 2),
    )

    assert metrics["recall@1"] == 0.5
    assert metrics["recall@2"] == 0.75
    assert metrics["mrr@2"] == 0.75


def test_router_metrics_report_accuracy_per_intent():
    metrics = router_metrics(
        expected=["ask", "draft", "draft", "clarify"],
        predicted=["ask", "ask", "draft", "clarify"],
    )

    assert metrics["accuracy"] == 0.75
    assert metrics["per_intent"]["draft"] == {"support": 2, "accuracy": 0.5}
    assert metrics["per_intent"]["out_of_scope"] == {
        "support": 0,
        "accuracy": None,
    }


def test_gold_set_has_more_than_100_questions_and_broad_article_coverage():
    rows = load_gold(ROOT / "evaluation" / "gold_retrieval.jsonl")

    assert len(rows) >= 100
    assert len({row.article_num for row in rows}) >= 25


def test_gold_source_validation_rejects_article_number_mismatch():
    article = Article(
        id="LEGIARTI123",
        num="L111-1",
        code_title="Code de la consommation",
        code_id="LEGITEXT1",
        path=["Livre I"],
        state="VIGUEUR",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        text="Le professionnel informe le consommateur.",
    )
    chunk = chunk_article(article)[0]
    retriever = DenseRetriever(
        [chunk],
        np.array([[1.0, 0.0]]),
        encode_query=lambda _: np.array([1.0, 0.0]),
    )
    question = GoldQuestion(
        id="sample",
        question="Que doit faire le professionnel ?",
        article_num="L111-2",
        expected_article_ids=["LEGIARTI123"],
    )

    with pytest.raises(ValueError, match="does not match"):
        validate_gold_sources([question], retriever.chunks)


def test_retrieval_evaluation_ranks_gold_at_article_level():
    articles = [
        Article(
            id="LEGIARTI1",
            num="L111-1",
            code_title="Code de la consommation",
            code_id="LEGITEXT1",
            path=["Livre I"],
            state="VIGUEUR",
            valid_from=date(2020, 1, 1),
            valid_to=None,
            text="Informations générales sur les contrats.",
        ),
        Article(
            id="LEGIARTI2",
            num="L221-18",
            code_title="Code de la consommation",
            code_id="LEGITEXT1",
            path=["Livre II"],
            state="VIGUEUR",
            valid_from=date(2020, 1, 1),
            valid_to=None,
            text="Délai de rétractation de quatorze jours.",
        ),
    ]
    chunks = [chunk_article(article)[0] for article in articles]
    retriever = DenseRetriever(
        chunks,
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        encode_query=lambda _: np.array([1.0, 0.0]),
        min_similarity=0.1,
    )
    row = GoldQuestion(
        id="retrieval-sample",
        question="rétractation",
        article_num="L221-18",
        expected_article_ids=["LEGIARTI2"],
    )

    metrics = evaluate_retrieval([row], retriever)

    assert metrics["aggregate"]["recall@1"] == 1.0
    assert metrics["aggregate"]["mrr@10"] == 1.0
    assert metrics["items"][0]["first_relevant_rank"] == 1
    bm25_metrics = evaluate_bm25_retrieval([row], chunks)
    assert bm25_metrics["aggregate"]["recall@1"] == 1.0


def test_retrieval_evaluation_uses_each_gold_rows_code_title():
    article = Article(
        id="LEGIARTI-CIVIL",
        num="1240",
        code_title="Code civil",
        code_id="LEGITEXT-CIVIL",
        path=["Livre III"],
        state="VIGUEUR",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        text=(
            "Tout fait quelconque de l'homme, qui cause un dommage à autrui, oblige celui par "
            "la faute duquel il est arrivé à le réparer."
        ),
    )
    chunk = chunk_article(article)[0]
    retriever = DenseRetriever(
        [chunk],
        np.array([[1.0, 0.0]]),
        encode_query=lambda _: np.array([1.0, 0.0]),
    )
    row = GoldQuestion(
        id="civil-1240",
        question="Quand une faute oblige-t-elle son auteur à réparer le dommage ?",
        article_num="1240",
        expected_article_ids=["LEGIARTI-CIVIL"],
        code_id="LEGITEXT-CIVIL",
        code_title="Code civil",
    )

    report = evaluate_retrieval([row], retriever)

    assert report["aggregate"]["recall@1"] == 1.0
    with pytest.raises(ValueError, match="does not belong"):
        validate_gold_sources([row.model_copy(update={"code_title": "Code pénal"})], [chunk])


def test_answer_quality_runner_records_local_judge_scores(monkeypatch):
    article = Article(
        id="LEGIARTI123",
        num="L111-1",
        code_title="Code de la consommation",
        code_id="LEGITEXT1",
        path=["Livre I"],
        state="VIGUEUR",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        text="Le professionnel informe le consommateur.",
    )
    chunk = chunk_article(article)[0]
    retriever = DenseRetriever(
        [chunk],
        np.array([[1.0, 0.0]]),
        encode_query=lambda _: np.array([1.0, 0.0]),
    )
    row = GoldQuestion(
        id="quality-sample",
        question="Que doit faire le professionnel ?",
        article_num="L111-1",
        expected_article_ids=["LEGIARTI123"],
    )
    monkeypatch.setattr(
        evaluation_run,
        "ask_question",
        lambda **_: AskResponse(
            answer="- Le professionnel informe le consommateur. (Code, art. L111-1)",
            sources=[chunk],
            prompt_version="ask-v1",
            llm_metadata={},
        ),
    )

    def fake_judge(**kwargs):
        assert kwargs["model"] == "judge-model"
        assert "Le professionnel informe le consommateur." in kwargs["user"]
        return QualityJudgement(
            faithfulness=0.9,
            answer_relevance=0.8,
            rationale="Supported and responsive.",
        ), {}

    monkeypatch.setattr(evaluation_run, "complete_structured", fake_judge)
    scores = evaluate_answer_quality(
        rows=[row],
        retriever=retriever,
        client=None,
        judge_model="judge-model",
        settings=Settings(llm_model="answer-model", _env_file=None),
        reasoning_effort=None,
        sample_size=1,
        seed=256,
    )

    assert scores["sample_size"] == scores["scored"] == 1
    assert scores["faithfulness"] == 0.9
    assert scores["answer_relevance"] == 0.8
    assert scores["items"][0]["answer_prompt_version"] == "ask-v1"
