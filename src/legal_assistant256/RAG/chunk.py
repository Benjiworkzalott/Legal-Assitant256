import argparse
import json
import re
from collections import Counter
from contextlib import ExitStack
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from .parse import Article

_CODE_NUM = re.compile(r"^[LRDA]\s?\d", re.I)


def normalize_num(num: str) -> str:
    num = num.strip()
    return num.upper() if _CODE_NUM.match(num) else num  # keeps "liminaire" as is


def is_annex(num: str) -> bool:
    return num.strip().lower().startswith("annexe")


class Chunk(BaseModel):
    id: str  # LEGIARTI...#0
    article_id: str
    num: str  # normalized: L221-18
    code_title: str
    section: str  # full path, for display and filters
    valid_from: date
    valid_to: date | None
    part: int
    text: str  # shown to the user / given to the LLM
    embed_text: str  # header + text, what we embed and index


def _split_lines(text: str, max_chars: int) -> list[str]:
    parts, cur, size = [], [], 0
    for ln in text.splitlines():
        if cur and size + len(ln) + 1 > max_chars:
            parts.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        parts.append("\n".join(cur))
    return parts


def chunk_article(a: Article, max_chars: int = 3000) -> list[Chunk]:
    if is_annex(a.num):
        return []
    num = normalize_num(a.num)
    ref = f"art. {num}" if _CODE_NUM.match(num) else f"article {num}"  # "article liminaire"
    header = f"{a.code_title}, {ref}"
    if a.path:
        header += " — " + " > ".join(a.path[-2:])
    out = []
    for i, body in enumerate(_split_lines(a.text, max_chars)):
        out.append(
            Chunk(
                id=f"{a.id}#{i}",
                article_id=a.id,
                num=num,
                code_title=a.code_title,
                section=" > ".join(a.path),
                valid_from=a.valid_from,
                valid_to=a.valid_to,
                part=i,
                text=body,
                embed_text=f"{header}\n{body}",
            )
        )
    return out


def chunk_corpus(
    src: Path,
    out: Path,
    per_code_dir: Path,
    manifest_path: Path,
    max_chars: int = 3000,
) -> int:
    per_code_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    section_counts: dict[str, Counter[str]] = {}
    writers = {}
    total = 0

    with ExitStack() as stack:
        source = stack.enter_context(src.open(encoding="utf-8"))
        combined_output = stack.enter_context(out.open("w", encoding="utf-8"))
        for line in source:
            if not line.strip():
                continue
            article = Article.model_validate_json(line)
            if not re.fullmatch(r"LEGITEXT\d+", article.code_id):
                raise ValueError(f"Unexpected DILA code ID: {article.code_id!r}")

            entry = entries.setdefault(
                article.code_id,
                {
                    "code_id": article.code_id,
                    "code_title": article.code_title,
                    "chunk_file": f"{article.code_id}.jsonl",
                    "chunk_count": 0,
                },
            )
            if entry["code_title"] != article.code_title:
                raise ValueError(
                    f"Conflicting code titles for {article.code_id}: "
                    f"{entry['code_title']!r} and {article.code_title!r}"
                )
            section_counts.setdefault(article.code_id, Counter())
            if article.code_id not in writers:
                code_path = per_code_dir / entry["chunk_file"]
                writers[article.code_id] = stack.enter_context(
                    code_path.open("w", encoding="utf-8")
                )

            for chunk in chunk_article(article, max_chars):
                serialized = chunk.model_dump_json() + "\n"
                combined_output.write(serialized)
                writers[article.code_id].write(serialized)
                entry["chunk_count"] += 1
                total += 1
                if chunk.section:
                    section_counts[article.code_id][chunk.section] += 1

    manifest = []
    for code_id in sorted(entries):
        entry = entries[code_id]
        if entry["chunk_count"] == 0:
            continue
        common_sections = sorted(
            section_counts[code_id].items(),
            key=lambda section: (-section[1], section[0]),
        )[:32]
        profile_text = "\n".join(
            [entry["code_title"], *(section for section, _ in common_sections)]
        )
        manifest.append({**entry, "profile_text": profile_text})
    if not manifest:
        raise ValueError(f"No chunks were produced from {src}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_name(f"{manifest_path.stem}.tmp")
    temporary_path.write_text(
        json.dumps({"codes": manifest}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("data/processed/all_codes_articles.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/processed/all_codes_chunks.jsonl"))
    p.add_argument("--per-code-dir", type=Path, default=Path("data/processed/all_codes_by_code"))
    p.add_argument("--manifest", type=Path, default=Path("data/processed/all_codes_manifest.json"))
    p.add_argument("--max-chars", type=int, default=3000)
    args = p.parse_args()
    count = chunk_corpus(
        args.src,
        args.out,
        args.per_code_dir,
        args.manifest,
        args.max_chars,
    )
    print("chunks:", count)
