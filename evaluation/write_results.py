import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_PATH = ROOT / "evaluation" / "runs.jsonl"
GOLD_MANIFEST_PATH = ROOT / "evaluation" / "gold_all_codes_manifest.json"
OUTPUT_PATH = ROOT / "evaluation" / "RESULTS.md"


def _read_runs(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _latest_all_codes_run(runs: list[dict]) -> dict:
    matches = [run for run in runs if run.get("mode") == "all-codes"]
    if not matches:
        raise ValueError("No all-codes evaluation exists in the results file")
    return matches[-1]


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _decimal(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def render_results(run: dict, gold_manifest: dict) -> str:
    metrics = run["metrics"]
    routing = metrics["code_routing"]
    retrieval = metrics["retrieval"]
    bm25 = metrics["bm25_baseline"]
    overall = retrieval["aggregate"]
    routed = retrieval["after_code_routing"]
    bm25_overall = bm25["aggregate"]
    bm25_routed = bm25["after_code_routing"]
    quality = metrics.get("answer_quality", {})
    lines = [
        "# Evaluation results",
        "",
        f"All-code run: `{run['run_id']}`.",
        "",
        "## Scope and method",
        "",
        (
            f"The all-code gold set contains **{gold_manifest['questions']:,} synthetic "
            f"questions** targeting **{gold_manifest['target_articles']:,} articles** "
            f"across **{gold_manifest['codes']} codes**. It was generated from the DILA "
            f"LEGI `{gold_manifest['source_snapshot']}` snapshot, selected as of "
            f"`{gold_manifest['selected_as_of']}`, using `{gold_manifest['generation_model']}` "
            f"and prompt `{gold_manifest['generation_prompt_version']}`. Up to four "
            "distinct articles were sampled per code and four question variants were "
            "generated per article."
        ),
        "",
        "The expected article IDs and code labels are checked against the processed "
        "corpus, but the generated question semantics have **not** been independently "
        "human-reviewed. Treat these numbers as diagnostic synthetic-benchmark results, "
        "not legal-quality claims. Metrics are article-level.",
        "",
        f"- Embedding model: `{run['config']['embedding_model']}`",
        f"- Dense similarity cutoff: `{run['config']['min_similarity']}`",
        f"- Gold dataset SHA-256: `{run['datasets']['all_codes_gold']['sha256']}`",
        f"- Run duration: {run['config']['total_run_seconds']:.1f}s",
        f"- Missing/stale vector-index build time included in run: "
        f"{run['config']['total_index_load_or_build_seconds']:.1f}s",
        "",
        "## End-to-end results",
        "",
        "The end-to-end columns account for code-router mistakes: if top-1 routing "
        "chooses the wrong code, the expected source cannot be retrieved.",
        "",
        f"Code routing accuracy: **{_percent(routing['accuracy'])}** "
        f"({routing['correct']}/{routing['total']}).",
        "",
        "| Metric | BGE-M3 oracle code | BGE-M3 + router | BM25 oracle code | BM25 + router |",
        "|---|---:|---:|---:|---:|",
        f"| Recall@1 | {_decimal(overall['recall@1'])} | {_decimal(routed['recall@1'])} | "
        f"{_decimal(bm25_overall['recall@1'])} | {_decimal(bm25_routed['recall@1'])} |",
        f"| Recall@3 | {_decimal(overall['recall@3'])} | {_decimal(routed['recall@3'])} | "
        f"{_decimal(bm25_overall['recall@3'])} | {_decimal(bm25_routed['recall@3'])} |",
        f"| Recall@5 | {_decimal(overall['recall@5'])} | {_decimal(routed['recall@5'])} | "
        f"{_decimal(bm25_overall['recall@5'])} | {_decimal(bm25_routed['recall@5'])} |",
        f"| Recall@10 | {_decimal(overall['recall@10'])} | {_decimal(routed['recall@10'])} | "
        f"{_decimal(bm25_overall['recall@10'])} | {_decimal(bm25_routed['recall@10'])} |",
        f"| MRR@10 | {_decimal(overall['mrr@10'])} | {_decimal(routed['mrr@10'])} | "
        f"{_decimal(bm25_overall['mrr@10'])} | {_decimal(bm25_routed['mrr@10'])} |",
        "",
        "Oracle-code columns force the known correct code and isolate retrieval "
        "quality. `+ router` columns zero out a query when top-1 routing selects the "
        "wrong code. BGE-M3 is the production dense retriever; BM25 is an evaluation "
        "baseline. These retrieval metrics do not evaluate answer generation.",
        "",
        "## Per-code scores",
        "",
        "| Code | Questions | Targets | Route accuracy | BGE R@10 | "
        "BGE + router R@10 | BM25 R@10 | BM25 + router R@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    per_code_routing = routing["per_code"]
    per_code_retrieval = retrieval["per_code"]
    for code_id, code_gold in sorted(
        gold_manifest["per_code"].items(), key=lambda item: item[1]["code_title"].casefold()
    ):
        route = per_code_routing[code_id]
        search = per_code_retrieval[code_id]
        lexical = bm25["per_code"][code_id]
        lines.append(
            f"| {code_gold['code_title']} | {code_gold['questions']} | "
            f"{code_gold['target_articles']} | {_percent(route['accuracy'])} | "
            f"{_decimal(search['recall@10'])} | "
            f"{_decimal(search['after_code_routing']['recall@10'])} | "
            f"{_decimal(lexical['oracle_code']['recall@10'])} | "
            f"{_decimal(lexical['after_code_routing']['recall@10'])} |"
        )
    lines.extend(
        [
            "",
            "## Answer quality spot check",
            "",
            (
                f"The deterministic sample contained {quality.get('sample_size', 0)} "
                f"questions: {quality.get('scored', 0)} scored and "
                f"{quality.get('abstained', 0)} abstained. Mean same-model "
                f"faithfulness: {_decimal(quality.get('faithfulness'))}; answer "
                f"relevance: {_decimal(quality.get('answer_relevance'))}. This is a "
                "small, non-independent LLM-judge diagnostic, not human review."
            ),
            "",
            "## Consumer-code comparison",
            "",
            "On the separate 112-question consumer-code set, the same-index benchmark "
            "reported BGE-M3 dense-only Recall@10 **0.920** / MRR@10 **0.644**, "
            "hybrid RRF **0.821 / 0.561**, and BM25-only **0.643 / 0.419**. This "
            "comparison is not a per-code all-corpus baseline.",
            "",
            "## Artifacts and limitations",
            "",
            "- Aggregate gold set: [`gold_all_codes.jsonl`](./gold_all_codes.jsonl)",
            "- Per-code sets: [`gold_by_code/`](./gold_by_code/)",
            "- Gold provenance and per-code question counts: "
            "[`gold_all_codes_manifest.json`](./gold_all_codes_manifest.json)",
            "- Full metrics, per-question ranks, routing decisions, and index timings: "
            "[`runs.jsonl`](./runs.jsonl)",
            "- Evaluation protocol: [`README.md`](./README.md)",
            "",
            "The set samples only a few articles per code and consists of model-generated "
            "paraphrases. It does not cover every provision, multi-code questions, "
            "temporal questions, or independent human query formulations. Review and "
            "expand the set before using it as a product release gate.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a Markdown report from the latest all-code run"
    )
    parser.add_argument("--runs", type=Path, default=RUNS_PATH)
    parser.add_argument("--gold-manifest", type=Path, default=GOLD_MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    runs = _read_runs(args.runs)
    run = (
        next((row for row in runs if row["run_id"] == args.run_id), None)
        if args.run_id
        else _latest_all_codes_run(runs)
    )
    if run is None:
        raise ValueError(f"No evaluation run found: {args.run_id}")
    gold_manifest = json.loads(args.gold_manifest.read_text(encoding="utf-8"))
    content = render_results(run, gold_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
