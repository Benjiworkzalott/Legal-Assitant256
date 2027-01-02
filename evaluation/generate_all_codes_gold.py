import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from legal_assistant256.llm import complete_structured, make_client
from legal_assistant256.RAG.chunk import chunk_article
from legal_assistant256.RAG.parse import Article
from legal_assistant256.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
ARTICLES_PATH = ROOT / "data" / "processed" / "all_codes_articles.jsonl"
MANIFEST_PATH = ROOT / "data" / "processed" / "all_codes_manifest.json"
OUTPUT_DIR = ROOT / "evaluation" / "gold_by_code"
AGGREGATE_PATH = ROOT / "evaluation" / "gold_all_codes.jsonl"
PROMPT_PATH = ROOT / "prompts" / "gold_question_generation.md"
SOURCE_SNAPSHOT = "2026-11-08"
ARTICLES_PER_CODE = 4
QUESTIONS_PER_ARTICLE = 4


class ArticleQuestions(BaseModel):
    article_id: str
    questions: list[str] = Field(min_length=QUESTIONS_PER_ARTICLE, max_length=QUESTIONS_PER_ARTICLE)


class GeneratedQuestions(BaseModel):
    articles: list[ArticleQuestions]


def _article_order(article: Article) -> str:
    return hashlib.sha256(f"phase3-gold-v1:{article.code_id}:{article.id}".encode()).hexdigest()


def select_articles(
    articles_path: Path,
    code_ids: set[str],
    as_of: date,
    max_per_code: int = ARTICLES_PER_CODE,
) -> dict[str, list[Article]]:
    grouped: dict[str, dict[str, list[Article]]] = defaultdict(lambda: defaultdict(list))
    with articles_path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            article = Article.model_validate_json(line)
            if article.code_id not in code_ids:
                continue
            if article.valid_from > as_of or (
                article.valid_to is not None and article.valid_to < as_of
            ):
                continue
            if len(article.text.strip()) < 50 or not chunk_article(article):
                continue
            section = article.path[-1] if article.path else "sans-section"
            grouped[article.code_id][section].append(article)

    selected: dict[str, list[Article]] = {}
    for code_id, sections in grouped.items():
        for articles in sections.values():
            articles.sort(key=_article_order)
        section_names = sorted(
            sections,
            key=lambda section: hashlib.sha256(f"{code_id}:{section}".encode()).hexdigest(),
        )
        chosen: list[Article] = []
        seen_ids: set[str] = set()
        while len(chosen) < max_per_code:
            added = False
            for section in section_names:
                candidates = sections[section]
                while candidates and candidates[0].id in seen_ids:
                    candidates.pop(0)
                if candidates:
                    article = candidates.pop(0)
                    chosen.append(article)
                    seen_ids.add(article.id)
                    added = True
                    if len(chosen) == max_per_code:
                        break
            if not added:
                break
        if chosen:
            selected[code_id] = chosen
    return selected


def _code_questions(
    code_title: str,
    articles: list[Article],
    client,
    model: str,
    system_prompt: str,
) -> list[dict]:
    sources = [
        {
            "article_id": article.id,
            "article_number": article.num,
            "section": " > ".join(article.path),
            "excerpt": article.text[:5000],
        }
        for article in articles
    ]
    generated, _ = complete_structured(
        client=client,
        model=model,
        system=system_prompt,
        user=json.dumps(
            {"articles": sources},
            ensure_ascii=False,
        ),
        schema=GeneratedQuestions,
    )
    expected_ids = {article.id for article in articles}
    actual_ids = [article.article_id for article in generated.articles]
    if len(actual_ids) != len(expected_ids) or set(actual_ids) != expected_ids:
        raise ValueError(f"Question generation returned wrong article IDs for {code_title}")

    by_id = {article.id: article for article in articles}
    rows = []
    for generated_article in generated.articles:
        article = by_id[generated_article.article_id]
        unique_questions = {question.strip() for question in generated_article.questions}
        if len(unique_questions) != QUESTIONS_PER_ARTICLE or any(
            not question for question in unique_questions
        ):
            raise ValueError(
                f"Question generation returned empty or duplicate questions for {article.id}"
            )
        for variant, question in enumerate(generated_article.questions, start=1):
            rows.append(
                {
                    "id": f"{article.code_id}-{article.id}-q{variant:02d}",
                    "question": question.strip(),
                    "article_num": article.num,
                    "expected_article_ids": [article.id],
                    "code_id": article.code_id,
                    "code_title": article.code_title,
                    "source_snapshot": SOURCE_SNAPSHOT,
                    "generation_prompt": "gold-question-v1",
                    "generation_model": model,
                    "synthetic": True,
                }
            )
    return rows


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate source-grounded synthetic gold questions for each indexed code"
    )
    parser.add_argument("--articles", type=Path, default=ARTICLES_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--aggregate", type=Path, default=AGGREGATE_PATH)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--force", action="store_true", help="Regenerate existing code sets")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    profiles = {row["code_id"]: row for row in manifest["codes"]}
    selected = select_articles(args.articles, set(profiles), args.as_of)
    if set(selected) != set(profiles):
        missing = sorted(set(profiles) - set(selected))
        raise ValueError(f"No eligible gold source article found for codes: {missing}")

    settings = get_settings()
    client = make_client(settings)
    prompt_content = PROMPT_PATH.read_text(encoding="utf-8")
    version, separator, prompt = prompt_content.partition("\n")
    if not separator or version != "version: gold-question-v1" or not prompt.strip():
        raise ValueError(f"Invalid gold-generation prompt: {PROMPT_PATH}")

    for code_id in sorted(profiles):
        output_path = args.output_dir / f"{code_id}.jsonl"
        if output_path.exists() and not args.force:
            continue
        code_rows = _code_questions(
            profiles[code_id]["code_title"],
            selected[code_id],
            client,
            settings.llm_model,
            prompt.strip(),
        )
        _write_jsonl_atomic(output_path, code_rows)
        print(
            f"{code_id} {profiles[code_id]['code_title']}: "
            f"{len(selected[code_id])} articles, {len(code_rows)} questions",
            flush=True,
        )

    aggregate_rows = []
    for code_id in sorted(profiles):
        code_path = args.output_dir / f"{code_id}.jsonl"
        with code_path.open(encoding="utf-8") as source:
            aggregate_rows.extend(json.loads(line) for line in source if line.strip())
    if len({row["id"] for row in aggregate_rows}) != len(aggregate_rows):
        raise ValueError("Per-code gold sets contain duplicate question IDs")
    _write_jsonl_atomic(args.aggregate, aggregate_rows)
    metadata = {
        "dataset": str(args.aggregate),
        "questions": len(aggregate_rows),
        "codes": len(profiles),
        "target_articles": len(
            {article_id for row in aggregate_rows for article_id in row["expected_article_ids"]}
        ),
        "source_snapshot": SOURCE_SNAPSHOT,
        "selected_as_of": args.as_of.isoformat(),
        "generation_prompt_version": "gold-question-v1",
        "generation_prompt_sha256": _sha256(PROMPT_PATH),
        "generation_model": settings.llm_model,
        "source_articles_sha256": _sha256(args.articles),
        "code_manifest_sha256": _sha256(args.manifest),
        "per_code": {
            code_id: {
                "code_title": profiles[code_id]["code_title"],
                "questions": sum(row["code_id"] == code_id for row in aggregate_rows),
                "target_articles": len(
                    {
                        article_id
                        for row in aggregate_rows
                        if row["code_id"] == code_id
                        for article_id in row["expected_article_ids"]
                    }
                ),
            }
            for code_id in sorted(profiles)
        },
        "human_reviewed": False,
    }
    metadata_path = args.aggregate.with_name("gold_all_codes_manifest.json")
    temporary_metadata_path = metadata_path.with_name(f"{metadata_path.name}.tmp")
    temporary_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_metadata_path.replace(metadata_path)
    print(
        f"aggregate: {len(aggregate_rows)} questions across "
        f"{len(profiles)} codes -> {args.aggregate}",
        flush=True,
    )


if __name__ == "__main__":
    main()
