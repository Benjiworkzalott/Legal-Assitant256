# src/legal_assistant/ingest/build.py
import argparse
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from .parse import parse_article


def build(src: Path, code_title: str, out: Path) -> None:
    stats, kept, code_ids = Counter(), {}, set()
    target = f">{code_title}</TITRE_TXT>".encode()
    for f in src.rglob("LEGIARTI*.xml"):
        stats["files"] += 1
        raw = f.read_bytes()
        try:
            a = parse_article(raw)
        except ValidationError as e:
            fields = ",".join(sorted({str(err["loc"][0]) for err in e.errors()}))
            stats[f"unparsable_fields:{fields}"] += 1
            if target in raw:
                stats["unparsable_IN_TARGET_CODE"] += 1
            continue
        except Exception as e:
            stats[f"unparsable:{type(e).__name__}"] += 1
            continue
        if a.code_title != code_title:
            continue
        stats[f"state:{a.state}"] += 1
        if a.state != "VIGUEUR":
            continue
        code_ids.add(a.code_id)
        if a.num in kept:
            stats["duplicate_num"] += 1
            if a.valid_from <= kept[a.num].valid_from:
                continue
        kept[a.num] = a
    assert len(code_ids) == 1, f"expected one code id, got {code_ids}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for a in sorted(kept.values(), key=lambda x: x.id):  # deterministic output
            fh.write(a.model_dump_json() + "\n")
    print(dict(stats), "| kept:", len(kept), "| code_id:", code_ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--code", default="Code de la consommation")
    p.add_argument("--out", type=Path, default=Path("data/processed/consommation.jsonl"))
    a = p.parse_args()
    build(a.src, a.code, a.out)
