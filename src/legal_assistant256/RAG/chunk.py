import argparse
import re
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("data/processed/consommation.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/processed/chunks.jsonl"))
    p.add_argument("--max-chars", type=int, default=3000)
    args = p.parse_args()
    n = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for line in args.src.read_text(encoding="utf-8").splitlines():
            for c in chunk_article(Article.model_validate_json(line), args.max_chars):
                fh.write(c.model_dump_json() + "\n")
                n += 1
    print("chunks:", n)
