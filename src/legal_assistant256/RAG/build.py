# src/legal_assistant/ingest/build.py
import argparse
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from .parse import parse_article

_IN_FORCE_ARTICLE = re.compile(
    rb"<META_ARTICLE>.*?<ETAT>\s*(?:VIGUEUR|VIGUEUR_DIFF)\s*</ETAT>",
    re.DOTALL,
)


def _find_code_root(src: Path) -> Path:
    candidates = (
        src,
        src / "LEGI",
        src / "code_en_vigueur" / "LEGI",
        src / "global" / "code_et_TNC_en_vigueur" / "code_en_vigueur" / "LEGI",
        src / "legi" / "global" / "code_et_TNC_en_vigueur" / "code_en_vigueur" / "LEGI",
        src / "LEGI" / "global" / "code_et_TNC_en_vigueur" / "code_en_vigueur" / "LEGI",
    )
    roots = [path for path in candidates if (path / "TEXT").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"Expected one in-force code LEGI directory below {src}, found: {roots}")
    return roots[0]


def _current_codes(root: Path, as_of: date) -> dict[str, str]:
    codes = {}
    for path in root.rglob("LEGITEXT*.xml"):
        if path.parent.name != "version":
            continue
        document = ET.parse(path).getroot()
        common = document.find("META/META_COMMUN")
        version = document.find("META/META_SPEC/META_TEXTE_VERSION")
        if common is None or version is None or common.findtext("NATURE") != "CODE":
            continue
        if version.findtext("ETAT") != "VIGUEUR":
            continue

        code_id = (common.findtext("ID") or "").strip()
        title = (version.findtext("TITREFULL") or version.findtext("TITRE") or "").strip()
        starts = (version.findtext("DATE_DEBUT") or "").strip()
        ends = (version.findtext("DATE_FIN") or "").strip()
        if starts and date.fromisoformat(starts) > as_of:
            continue
        if ends and ends != "2999-01-01" and date.fromisoformat(ends) < as_of:
            continue
        if not code_id or not title:
            raise ValueError(f"Active code metadata is missing its ID or title: {path}")
        codes[code_id] = title
    return codes


def build(
    src: Path,
    out: Path,
    *,
    as_of: date,
    code_title: str | None = None,
) -> None:
    root = _find_code_root(src)
    codes = _current_codes(root, as_of)
    if code_title is not None:
        codes = {code_id: title for code_id, title in codes.items() if title == code_title}
        if not codes:
            raise ValueError(f"No in-force code found with title {code_title!r} as of {as_of}")

    stats, kept = Counter(), {}
    for f in root.rglob("LEGIARTI*.xml"):
        stats["files"] += 1
        raw = f.read_bytes()
        if _IN_FORCE_ARTICLE.search(raw) is None:
            stats["not_in_force_state"] += 1
            continue
        try:
            a = parse_article(raw)
        except ValidationError as e:
            fields = ",".join(sorted({str(err["loc"][0]) for err in e.errors()}))
            stats[f"unparsable_fields:{fields}"] += 1
            continue
        except Exception as e:
            stats[f"unparsable:{type(e).__name__}"] += 1
            continue
        if a.code_id not in codes:
            stats["not_in_active_code_manifest"] += 1
            continue
        stats[f"state:{a.state}"] += 1
        if a.valid_from > as_of or (a.valid_to is not None and a.valid_to < as_of):
            stats["outside_effective_date"] += 1
            continue
        a = a.model_copy(update={"code_title": codes[a.code_id]})
        key = (a.code_id, a.num)
        if key in kept:
            stats["duplicate_num"] += 1
            previous = kept[key]
            if (a.valid_from, a.id) <= (previous.valid_from, previous.id):
                continue
        kept[key] = a
    if not kept:
        raise ValueError(f"No current articles found for the selected codes in {root}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for a in sorted(kept.values(), key=lambda article: (article.code_title, article.id)):
            fh.write(a.model_dump_json() + "\n")
    print(dict(stats), "| kept:", len(kept), "| codes:", len(codes), "| as_of:", as_of)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument(
        "--code",
        help="Build one code by its full DILA title; defaults to all active codes",
    )
    p.add_argument("--as-of", type=date.fromisoformat, required=True)
    p.add_argument("--out", type=Path, default=Path("data/processed/all_codes_articles.jsonl"))
    a = p.parse_args()
    build(a.src, a.out, as_of=a.as_of, code_title=a.code)
