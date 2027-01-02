import argparse
import hashlib
import json
import random
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import mean

from openai import OpenAI
from pydantic import BaseModel, Field

from legal_assistant256.llm import complete_structured, make_client
from legal_assistant256.RAG.ask import AskResponse, ask_question
from legal_assistant256.RAG.chunk import Chunk
from legal_assistant256.RAG.retrieve import (
    DEFAULT_EMBEDDING_MODEL,
    BM25Index,
    DenseRetriever,
    load_chunks,
    load_retriever,
)
from legal_assistant256.schemas import Intent, RouterOutput
from legal_assistant256.settings import Settings, get_settings

ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = ROOT / "evaluation" / "gold_retrieval.jsonl"
ROUTER_PATH = ROOT / "prompts" / "router_test.jsonl"
ROUTER_PROMPT_PATH = ROOT / "prompts" / "router.md"
JUDGE_PROMPT_PATH = ROOT / "evaluation" / "quality_judge.md"
CHUNKS_PATH = ROOT / "data" / "processed" / "all_codes_chunks.jsonl"
INDEX_PATH = ROOT / "data" / "processed" / "all_codes_vectors.npz"
RESULTS_PATH = ROOT / "evaluation" / "runs.jsonl"
TOP_K_VALUES = (1, 3, 5, 10)


class GoldQuestion(BaseModel):
    id: str
    question: str = Field(min_length=1)
    article_num: str
    expected_article_ids: list[str] = Field(min_length=1)
    code_id: str | None = None
    code_title: str = "Code de la consommation"


class QualityJudgement(BaseModel):
    faithfulness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    rationale: str = Field(max_length=400)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_gold(path: Path = GOLD_PATH) -> list[GoldQuestion]:
    with path.open(encoding="utf-8") as source:
        rows = [GoldQuestion.model_validate_json(line) for line in source if line.strip()]
    if len(rows) < 100:
        raise ValueError(f"Retrieval gold set must contain at least 100 questions: {path}")
    if len({row.id for row in rows}) != len(rows):
        raise ValueError(f"Retrieval gold set contains duplicate question IDs: {path}")
    return rows


def validate_gold_sources(rows: Sequence[GoldQuestion], chunks: Sequence[Chunk]) -> None:
    article_numbers: dict[str, set[str]] = {}
    article_validity: dict[str, list[bool]] = {}
    article_codes: dict[str, set[str]] = {}
    today = date.today()
    for chunk in chunks:
        article_numbers.setdefault(chunk.article_id, set()).add(chunk.num)
        article_codes.setdefault(chunk.article_id, set()).add(chunk.code_title)
        article_validity.setdefault(chunk.article_id, []).append(
            chunk.valid_from <= today and (chunk.valid_to is None or chunk.valid_to >= today)
        )
    for row in rows:
        for article_id in row.expected_article_ids:
            if article_id not in article_numbers:
                raise ValueError(
                    f"{row.id} refers to an article missing from the indexed corpus: {article_id}"
                )
            if row.article_num not in article_numbers[article_id]:
                raise ValueError(
                    f"{row.id} article number {row.article_num} does not match {article_id}"
                )
            if row.code_title not in article_codes[article_id]:
                raise ValueError(f"{row.id} expected article does not belong to {row.code_title}")
            if not any(article_validity[article_id]):
                raise ValueError(f"{row.id} refers to an article not in force today: {article_id}")


def evaluate_retrieval(rows: Sequence[GoldQuestion], retriever: DenseRetriever) -> dict:

    validate_gold_sources(rows, retriever.chunks)
    retrieved: list[list[str]] = []
    for row in rows:
        hits = retriever.retrieve(
            row.question,
            top_k=len(retriever.chunks),
            code_title=row.code_title,
            as_of=date.today(),
        )
        article_ids = list(dict.fromkeys(hit.chunk.article_id for hit in hits))
        retrieved.append(article_ids)
    return _retrieval_report(rows, retrieved)


def evaluate_bm25_retrieval(rows: Sequence[GoldQuestion], chunks: Sequence[Chunk]) -> dict:
    validate_gold_sources(rows, chunks)
    ranker = BM25Index(chunks)
    today = date.today()
    retrieved: list[list[str]] = []
    for row in rows:
        eligible = [
            index
            for index, chunk in enumerate(chunks)
            if chunk.code_title == row.code_title
            and chunk.valid_from <= today
            and (chunk.valid_to is None or chunk.valid_to >= today)
        ]
        scores = ranker.scores(row.question, eligible)
        ranked = sorted(
            (index for index in eligible if scores[index] > 0),
            key=lambda index: (-scores[index], chunks[index].id),
        )
        retrieved.append(list(dict.fromkeys(chunks[index].article_id for index in ranked)))
    return _retrieval_report(rows, retrieved)


def _retrieval_report(rows: Sequence[GoldQuestion], retrieved: Sequence[Sequence[str]]) -> dict:
    from .metrics import retrieval_metrics

    expected = [set(row.expected_article_ids) for row in rows]
    metrics = retrieval_metrics(expected, retrieved, TOP_K_VALUES)
    metrics["unique_expected_articles"] = len(
        {article_id for row in rows for article_id in row.expected_article_ids}
    )
    items = []
    for row, expected_ids, article_ids in zip(rows, expected, retrieved, strict=True):
        rank = next(
            (
                position
                for position, article_id in enumerate(article_ids, start=1)
                if article_id in expected_ids
            ),
            None,
        )
        items.append(
            {
                "question_id": row.id,
                "expected_article_ids": sorted(expected_ids),
                "retrieved_article_ids_at_10": article_ids[:10],
                "first_relevant_rank": rank,
            }
        )
    return {"aggregate": metrics, "items": items}


def evaluate_router(
    client: OpenAI,
    model: str,
    prompt: str,
    rows: Sequence[dict],
    reasoning_effort: str | None,
) -> dict:
    from .metrics import router_metrics

    expected: list[str] = []
    predicted: list[str] = []
    latencies: list[float] = []
    misclassifications = []
    for row in rows:
        actual = Intent(row["intent"]).value
        output, metadata = complete_structured(
            client=client,
            model=model,
            system=prompt,
            user=row["query"],
            schema=RouterOutput,
            reasoning_effort=reasoning_effort,
        )
        expected.append(actual)
        predicted.append(output.intent.value)
        latencies.append(float(metadata["latency_s"]))
        if actual != output.intent.value:
            misclassifications.append(
                {
                    "query": row["query"],
                    "expected": actual,
                    "predicted": output.intent.value,
                }
            )

    metrics = router_metrics(expected, predicted)
    metrics["mean_latency_s"] = mean(latencies)
    metrics["misclassifications"] = misclassifications
    return metrics


def _quality_candidates(
    rows: Sequence[GoldQuestion], sample_size: int, seed: int
) -> list[GoldQuestion]:
    one_per_article: dict[str, GoldQuestion] = {}
    for row in rows:
        for article_id in row.expected_article_ids:
            one_per_article.setdefault(article_id, row)
    candidates = sorted(one_per_article.values(), key=lambda row: row.id)
    return random.Random(seed).sample(candidates, min(sample_size, len(candidates)))


def evaluate_answer_quality(
    rows: Sequence[GoldQuestion],
    retriever: DenseRetriever,
    client: OpenAI,
    judge_model: str,
    settings: Settings,
    reasoning_effort: str | None,
    sample_size: int,
    seed: int,
) -> dict:
    if sample_size < 1:
        return {"sample_size": 0, "scored": 0, "abstained": 0}
    prompt_content = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    judge_version, separator, judge_prompt = prompt_content.partition("\n")
    if not separator or not judge_version.startswith("version: ") or not judge_prompt.strip():
        raise ValueError(f"Invalid evaluation prompt header: {JUDGE_PROMPT_PATH}")
    judge_version = judge_version.removeprefix("version: ").strip()
    candidates = _quality_candidates(rows, sample_size, seed)
    scores = []
    abstained = 0
    for row in candidates:
        response: AskResponse = ask_question(
            question=row.question,
            retriever=retriever,
            client=client,
            settings=settings,
            top_k=5,
            code_title=row.code_title,
            as_of=date.today(),
        )
        if not response.sources:
            abstained += 1
            continue
        context = [
            {
                "article_id": chunk.article_id,
                "article_num": chunk.num,
                "code": chunk.code_title,
                "excerpt": chunk.text,
            }
            for chunk in response.sources
        ]
        user = json.dumps(
            {
                "question": row.question,
                "retrieved_sources": context,
                "answer": response.answer,
            },
            ensure_ascii=False,
        )
        judgement, _ = complete_structured(
            client=client,
            model=judge_model,
            system=judge_prompt.strip(),
            user=user,
            schema=QualityJudgement,
            reasoning_effort=reasoning_effort,
        )
        scores.append(
            {
                "question_id": row.id,
                "answer_prompt_version": response.prompt_version,
                "faithfulness": judgement.faithfulness,
                "answer_relevance": judgement.answer_relevance,
            }
        )

    return {
        "judge_prompt_version": judge_version,
        "judge_model": judge_model,
        "sample_size": len(candidates),
        "scored": len(scores),
        "abstained": abstained,
        "faithfulness": mean(score["faithfulness"] for score in scores) if scores else None,
        "answer_relevance": mean(score["answer_relevance"] for score in scores) if scores else None,
        "items": scores,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _append_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the French legal RAG baseline")
    parser.add_argument("--mode", choices=("all", "bm25", "retrieval", "router"), default="all")
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--router-data", type=Path, default=ROUTER_PATH)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--quality-sample-size", type=int, default=10)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-base-url", default=None)
    args = parser.parse_args()
    if args.quality_sample_size < 0:
        parser.error("--quality-sample-size must not be negative")

    settings = get_settings()
    client = make_client(settings)
    embedding_model = args.embedding_model or settings.embedding_model or DEFAULT_EMBEDDING_MODEL
    embedding_base_url = (
        args.embedding_base_url or settings.embedding_base_url or settings.llm_base_url
    )
    embedding_api_key = (
        settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
    )
    timestamp = datetime.now(UTC)
    run_id = timestamp.strftime("%Y%m%dT%H%M%SZ") + f"-{args.mode}"
    result = {
        "run_id": run_id,
        "started_at_utc": timestamp.isoformat(),
        "mode": args.mode,
        "config": {
            "llm_model": settings.llm_model,
            "embedding_provider": "ollama" if args.mode in ("all", "retrieval") else None,
            "embedding_model": embedding_model if args.mode in ("all", "retrieval") else None,
            "retrieval_strategy": (
                "BM25 k1=1.5 b=0.75"
                if args.mode == "bm25"
                else "BGE-M3 dense-only cosine"
                if args.mode in ("all", "retrieval")
                else None
            ),
            "min_similarity": (args.min_similarity if args.mode in ("all", "retrieval") else None),
            "judge_model": (settings.llm_model if args.mode in ("all", "retrieval") else None),
        },
        "datasets": {},
        "metrics": {},
    }

    if args.mode in ("all", "bm25", "retrieval"):
        gold_rows = load_gold(args.gold)
        result["datasets"]["retrieval"] = {
            "sha256": _sha256(args.gold),
            "questions": len(gold_rows),
        }

    if args.mode in ("all", "bm25"):
        chunks = load_chunks(args.chunks)
        result["metrics"]["bm25"] = evaluate_bm25_retrieval(gold_rows, chunks)

    if args.mode in ("all", "retrieval"):
        retriever = load_retriever(
            args.chunks,
            args.index,
            model_name=embedding_model,
            base_url=embedding_base_url,
            timeout_s=settings.embedding_timeout_s,
            api_key=embedding_api_key,
            min_similarity=args.min_similarity,
        )
        result["config"]["embedding_digest"] = retriever.embedding_digest
        result["metrics"]["retrieval"] = evaluate_retrieval(gold_rows, retriever)
        if args.quality_sample_size:
            result["metrics"]["answer_quality"] = evaluate_answer_quality(
                rows=gold_rows,
                retriever=retriever,
                client=client,
                judge_model=settings.llm_model,
                settings=settings,
                reasoning_effort=settings.llm_reasoning_effort,
                sample_size=args.quality_sample_size,
                seed=256,
            )

    if args.mode in ("all", "router"):
        router_rows = _read_jsonl(args.router_data)
        if not router_rows:
            raise ValueError(f"Router evaluation set is empty: {args.router_data}")
        router_prompt = ROUTER_PROMPT_PATH.read_text(encoding="utf-8")
        result["datasets"]["router"] = {
            "sha256": _sha256(args.router_data),
            "examples": len(router_rows),
        }
        result["config"]["router_prompt_sha256"] = _sha256(ROUTER_PROMPT_PATH)
        result["metrics"]["router"] = evaluate_router(
            client,
            settings.llm_model,
            router_prompt,
            router_rows,
            settings.llm_reasoning_effort,
        )

    result["completed_at_utc"] = datetime.now(UTC).isoformat()
    _append_result(args.results, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
