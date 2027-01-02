import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from legal_assistant256.llm import make_client
from legal_assistant256.RAG.code_router import load_code_router
from legal_assistant256.RAG.embeddings import OllamaEmbeddings
from legal_assistant256.RAG.retrieve import DEFAULT_EMBEDDING_MODEL, load_retriever
from legal_assistant256.settings import get_settings

from .metrics import retrieval_metrics
from .run import (
    RESULTS_PATH,
    _append_result,
    _quality_candidates,
    _retrieval_report,
    _sha256,
    evaluate_answer_quality,
    evaluate_bm25_retrieval,
    load_gold,
    validate_gold_sources,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "processed" / "all_codes_manifest.json"
CHUNKS_DIR = ROOT / "data" / "processed" / "all_codes_by_code"
INDEX_DIR = ROOT / "data" / "processed" / "all_codes_vectors"
PROFILE_INDEX_PATH = ROOT / "data" / "processed" / "all_codes_profile_vectors.npz"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate BGE-M3 routing and dense retrieval on every indexed code"
    )
    parser.add_argument("--gold", type=Path, default=ROOT / "evaluation" / "gold_all_codes.jsonl")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--profile-index", type=Path, default=PROFILE_INDEX_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--quality-sample-size", type=int, default=10)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-base-url", default=None)
    args = parser.parse_args()
    if args.quality_sample_size < 0:
        parser.error("--quality-sample-size must not be negative")
    if args.embedding_batch_size < 1:
        parser.error("--embedding-batch-size must be at least one")

    settings = get_settings()
    run_started_at = datetime.now(UTC)
    run_started_perf = perf_counter()
    embedding_model_name = (
        args.embedding_model or settings.embedding_model or DEFAULT_EMBEDDING_MODEL
    )
    embedding_base_url = (
        args.embedding_base_url or settings.embedding_base_url or settings.llm_base_url
    )
    embedding_api_key = (
        settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
    )
    gold_rows = load_gold(args.gold)
    profiles = json.loads(args.manifest.read_text(encoding="utf-8"))["codes"]
    profile_by_id = {profile["code_id"]: profile for profile in profiles}
    profile_by_title = {profile["code_title"]: profile for profile in profiles}

    groups: dict[str, list] = defaultdict(list)
    for row in gold_rows:
        profile = (
            profile_by_id.get(row.code_id) if row.code_id else profile_by_title.get(row.code_title)
        )
        if profile is None or profile["code_title"] != row.code_title:
            raise ValueError(f"{row.id} refers to an unknown code: {row.code_title}")
        if row.code_id and row.code_id != profile["code_id"]:
            raise ValueError(f"{row.id} code ID does not match {row.code_title}")
        groups[profile["code_id"]].append(row)
    missing = sorted(set(profile_by_id) - set(groups))
    if missing:
        raise ValueError(f"Gold set has no questions for indexed codes: {missing}")

    router = load_code_router(
        args.manifest,
        args.profile_index,
        args.chunks_dir,
        args.index_dir,
        model_name=embedding_model_name,
        base_url=embedding_base_url,
        timeout_s=settings.embedding_timeout_s,
        api_key=embedding_api_key,
        min_similarity=args.min_similarity,
    )
    embedding_model = OllamaEmbeddings(
        embedding_base_url,
        embedding_model_name,
        settings.embedding_timeout_s,
        embedding_api_key,
    )
    questions = [row.question for row in gold_rows]
    query_vectors = embedding_model.embed(questions, batch_size=args.embedding_batch_size)
    vector_by_question = {
        row.question: vector for row, vector in zip(gold_rows, query_vectors, strict=True)
    }

    routing_items = []
    routing_expected = []
    routing_predicted = []
    for row in gold_rows:
        route = router.route_embedded(row.question, vector_by_question[row.question])
        expected_code_id = row.code_id or profile_by_title[row.code_title]["code_id"]
        routing_expected.append(expected_code_id)
        routing_predicted.append(route.code_id)
        routing_items.append(
            {
                "question_id": row.id,
                "expected_code_id": expected_code_id,
                "predicted_code_id": route.code_id,
                "similarity": route.similarity,
            }
        )
    routing_by_code = {}
    for code_id in groups:
        expected_count = sum(item["expected_code_id"] == code_id for item in routing_items)
        correct_count = sum(
            item["expected_code_id"] == code_id and item["predicted_code_id"] == code_id
            for item in routing_items
        )
        routing_by_code[code_id] = {
            "code_title": profile_by_id[code_id]["code_title"],
            "questions": expected_count,
            "correct": correct_count,
            "accuracy": correct_count / expected_count,
        }

    quality_rows = (
        _quality_candidates(gold_rows, args.quality_sample_size, seed=256)
        if args.quality_sample_size
        else []
    )
    quality_by_code: dict[str, list] = defaultdict(list)
    for row in quality_rows:
        code_id = row.code_id or profile_by_title[row.code_title]["code_id"]
        quality_by_code[code_id].append(row)

    retrieval_by_code = {}
    bm25_by_code = {}
    all_items = []
    bm25_items = []
    quality_results = []
    code_load_seconds = {}
    llm_client = make_client(settings) if quality_rows else None
    for position, code_id in enumerate(sorted(groups), start=1):
        profile = profile_by_id[code_id]
        chunks_path = args.chunks_dir / profile["chunk_file"]
        index_path = args.index_dir / f"{code_id}.npz"
        index_file_present = index_path.exists()
        load_started = perf_counter()
        retriever = load_retriever(
            chunks_path,
            index_path,
            model_name=embedding_model_name,
            base_url=embedding_base_url,
            timeout_s=settings.embedding_timeout_s,
            api_key=embedding_api_key,
            min_similarity=args.min_similarity,
            batch_size=args.embedding_batch_size,
        )
        code_load_seconds[code_id] = perf_counter() - load_started
        retriever.encode_query = lambda query, vectors=vector_by_question: vectors[query]
        validate_gold_sources(groups[code_id], retriever.chunks)
        report = _retrieval_report(
            groups[code_id],
            [
                list(
                    dict.fromkeys(
                        hit.chunk.article_id
                        for hit in retriever.retrieve(
                            row.question,
                            top_k=len(retriever.chunks),
                            code_title=profile["code_title"],
                        )
                    )
                )
                for row in groups[code_id]
            ],
        )
        bm25_report = evaluate_bm25_retrieval(groups[code_id], retriever.chunks)
        retrieval_by_code[code_id] = {
            "code_title": profile["code_title"],
            "questions": len(groups[code_id]),
            "unique_expected_articles": report["aggregate"]["unique_expected_articles"],
            "chunks": len(retriever.chunks),
            "index_file_present_before_run": index_file_present,
            "index_load_or_build_seconds": round(code_load_seconds[code_id], 3),
            **{
                key: value
                for key, value in report["aggregate"].items()
                if key not in {"num_queries", "unique_expected_articles"}
            },
        }
        bm25_by_code[code_id] = bm25_report["aggregate"]
        all_items.extend(report["items"])
        bm25_items.extend(bm25_report["items"])

        if quality_by_code.get(code_id):
            quality_report = evaluate_answer_quality(
                rows=quality_by_code[code_id],
                retriever=retriever,
                client=llm_client,
                judge_model=settings.llm_model,
                settings=settings,
                reasoning_effort=settings.llm_reasoning_effort,
                sample_size=len(quality_by_code[code_id]),
                seed=256,
            )
            quality_results.append(quality_report)
        print(
            f"[{position}/{len(groups)}] {profile['code_title']}: "
            f"{len(groups[code_id])} queries, {len(retriever.chunks)} chunks, "
            f"index file {'present' if index_file_present else 'built'} "
            f"in {code_load_seconds[code_id]:.1f}s",
            flush=True,
        )

    article_ids_by_question = {row.id: set(row.expected_article_ids) for row in gold_rows}
    expected = [article_ids_by_question[item["question_id"]] for item in all_items]
    retrieved = [item["retrieved_article_ids_at_10"] for item in all_items]
    aggregate_retrieval = retrieval_metrics(expected, retrieved)
    aggregate_retrieval["num_queries"] = len(gold_rows)
    aggregate_retrieval["unique_expected_articles"] = len(
        {article_id for row in gold_rows for article_id in row.expected_article_ids}
    )
    bm25_expected = [article_ids_by_question[item["question_id"]] for item in bm25_items]
    bm25_retrieved = [item["retrieved_article_ids_at_10"] for item in bm25_items]
    aggregate_bm25 = retrieval_metrics(bm25_expected, bm25_retrieved)
    aggregate_bm25["num_queries"] = len(gold_rows)
    aggregate_bm25["unique_expected_articles"] = aggregate_retrieval["unique_expected_articles"]
    routing_correct_by_question = {
        item["question_id"]: item["expected_code_id"] == item["predicted_code_id"]
        for item in routing_items
    }
    end_to_end_retrieved = [
        item["retrieved_article_ids_at_10"]
        if routing_correct_by_question[item["question_id"]]
        else []
        for item in all_items
    ]
    end_to_end_metrics = retrieval_metrics(expected, end_to_end_retrieved)
    end_to_end_metrics["num_queries"] = len(gold_rows)
    end_to_end_metrics["unique_expected_articles"] = aggregate_retrieval["unique_expected_articles"]
    bm25_after_route_retrieved = [
        item["retrieved_article_ids_at_10"]
        if routing_correct_by_question[item["question_id"]]
        else []
        for item in bm25_items
    ]
    bm25_after_route = retrieval_metrics(bm25_expected, bm25_after_route_retrieved)
    bm25_after_route["num_queries"] = len(gold_rows)
    bm25_after_route["unique_expected_articles"] = aggregate_retrieval["unique_expected_articles"]
    expected_by_question = {row.id: set(row.expected_article_ids) for row in gold_rows}
    for code_id, code_rows in groups.items():
        code_row_ids = {row.id for row in code_rows}
        code_items = [item for item in all_items if item["question_id"] in code_row_ids]
        code_expected = [expected_by_question[item["question_id"]] for item in code_items]
        code_oracle_retrieved = [item["retrieved_article_ids_at_10"] for item in code_items]
        code_end_to_end_retrieved = [
            retrieved_ids if routing_correct_by_question[item["question_id"]] else []
            for item, retrieved_ids in zip(code_items, code_oracle_retrieved, strict=True)
        ]
        retrieval_by_code[code_id]["after_code_routing"] = retrieval_metrics(
            code_expected, code_end_to_end_retrieved
        )
        code_bm25_items = [item for item in bm25_items if item["question_id"] in code_row_ids]
        code_bm25_expected = [expected_by_question[item["question_id"]] for item in code_bm25_items]
        code_bm25_after_route = [
            item["retrieved_article_ids_at_10"]
            if routing_correct_by_question[item["question_id"]]
            else []
            for item in code_bm25_items
        ]
        bm25_by_code[code_id] = {
            "oracle_code": bm25_by_code[code_id],
            "after_code_routing": retrieval_metrics(code_bm25_expected, code_bm25_after_route),
        }
    total_quality_scores = [item for result in quality_results for item in result.get("items", [])]
    answer_quality = {
        "sample_size": len(quality_rows),
        "scored": sum(result["scored"] for result in quality_results),
        "abstained": sum(result["abstained"] for result in quality_results),
        "faithfulness": (
            mean(item["faithfulness"] for item in total_quality_scores)
            if total_quality_scores
            else None
        ),
        "answer_relevance": (
            mean(item["answer_relevance"] for item in total_quality_scores)
            if total_quality_scores
            else None
        ),
        "items": total_quality_scores,
    }

    completed = {
        "run_id": run_started_at.strftime("%Y%m%dT%H%M%SZ") + "-all-codes",
        "started_at_utc": run_started_at.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "mode": "all-codes",
        "config": {
            "embedding_provider": "ollama",
            "embedding_model": embedding_model_name,
            "embedding_digest": retriever.embedding_digest,
            "retrieval_strategy": "BGE-M3 dense-only cosine",
            "min_similarity": args.min_similarity,
            "embedding_batch_size": args.embedding_batch_size,
            "answer_judge_model": settings.llm_model if quality_rows else None,
            "index_dir": str(args.index_dir),
            "total_index_load_or_build_seconds": round(sum(code_load_seconds.values()), 3),
            "total_run_seconds": round(perf_counter() - run_started_perf, 3),
        },
        "datasets": {
            "all_codes_gold": {
                "sha256": _sha256(args.gold),
                "questions": len(gold_rows),
                "codes": len(groups),
                "target_articles": len(
                    {article_id for row in gold_rows for article_id in row.expected_article_ids}
                ),
            }
        },
        "metrics": {
            "code_routing": {
                "correct": sum(
                    expected_id == predicted_id
                    for expected_id, predicted_id in zip(
                        routing_expected, routing_predicted, strict=True
                    )
                ),
                "total": len(gold_rows),
                "accuracy": sum(
                    expected_id == predicted_id
                    for expected_id, predicted_id in zip(
                        routing_expected, routing_predicted, strict=True
                    )
                )
                / len(gold_rows),
                "per_code": routing_by_code,
                "items": routing_items,
            },
            "retrieval": {
                "aggregate": aggregate_retrieval,
                "after_code_routing": end_to_end_metrics,
                "per_code": retrieval_by_code,
                "items": all_items,
            },
            "bm25_baseline": {
                "aggregate": aggregate_bm25,
                "after_code_routing": bm25_after_route,
                "per_code": bm25_by_code,
                "items": bm25_items,
            },
            "answer_quality": answer_quality,
        },
    }
    _append_result(args.results, completed)
    print(json.dumps(completed, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
