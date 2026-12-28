# src/legal_assistant/ingest/parse.py
import re
import xml.etree.ElementTree as ET
from datetime import date

from pydantic import BaseModel

OPEN_END = date(2999, 1, 1)


class Article(BaseModel):
    id: str  # LEGIARTI...
    num: str  # L221-18
    code_title: str
    code_id: str  # LEGITEXT...
    path: list[str]  # section hierarchy, root -> leaf
    state: str
    valid_from: date
    valid_to: date | None  # None = open-ended
    text: str
    nota: str = ""


def _date(s: str | None) -> date | None:
    d = date.fromisoformat(s) if s else None
    return None if d == OPEN_END else d


def _clean(el: ET.Element | None) -> str:
    if el is None:
        return ""
    for br in el.iter("br"):
        br.tail = "\n" + (br.tail or "")
    raw = "".join(el.itertext())
    lines = (re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in raw.splitlines())
    return "\n".join(ln for ln in lines if ln)


def parse_article(xml: bytes) -> Article:
    root = ET.fromstring(xml)
    meta = root.find("META")
    spec = meta.find("META_SPEC/META_ARTICLE")
    texte = root.find("CONTEXTE/TEXTE")
    return Article(
        id=meta.findtext("META_COMMUN/ID"),
        num=spec.findtext("NUM", "").strip(),
        code_title=(texte.findtext("TITRE_TXT") or "").strip(),
        code_id=texte.get("cid"),
        path=[(t.text or "").strip() for t in texte.iter("TITRE_TM")],
        state=spec.findtext("ETAT"),
        valid_from=_date(spec.findtext("DATE_DEBUT")),
        valid_to=_date(spec.findtext("DATE_FIN")),
        text=_clean(root.find("BLOC_TEXTUEL/CONTENU")),
        nota=_clean(root.find("NOTA/CONTENU")),
    )
