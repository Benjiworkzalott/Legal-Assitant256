import json
from datetime import date

from legal_assistant256.RAG.build import build


def _code_metadata(code_id: str, title: str, state: str = "VIGUEUR") -> str:
    return f"""\
<TEXTE>
  <META><META_COMMUN>
    <ID>{code_id}</ID><NATURE>CODE</NATURE>
  </META_COMMUN><META_SPEC><META_TEXTE_VERSION>
    <TITREFULL>{title}</TITREFULL><ETAT>{state}</ETAT>
    <DATE_DEBUT>2000-01-01</DATE_DEBUT><DATE_FIN>2999-01-01</DATE_FIN>
  </META_TEXTE_VERSION></META_SPEC></META>
</TEXTE>
"""


def _article(
    article_id: str,
    code_id: str,
    title: str,
    number: str,
    start: str = "2020-01-01",
    state: str = "VIGUEUR",
) -> str:
    return f"""\
<ARTICLE>
  <META><META_COMMUN><ID>{article_id}</ID></META_COMMUN>
  <META_SPEC><META_ARTICLE>
    <NUM>{number}</NUM><ETAT>{state}</ETAT>
    <DATE_DEBUT>{start}</DATE_DEBUT><DATE_FIN>2999-01-01</DATE_FIN>
  </META_ARTICLE></META_SPEC></META>
  <CONTEXTE><TEXTE cid="{code_id}">
    <TITRE_TXT>{title}</TITRE_TXT>
  </TEXTE></CONTEXTE>
  <BLOC_TEXTUEL><CONTENU>Texte de test.</CONTENU></BLOC_TEXTUEL>
</ARTICLE>
"""


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_build_indexes_all_current_codes_and_keeps_effective_articles(tmp_path):
    root = tmp_path / "source" / "code_en_vigueur" / "LEGI"
    code_dir = root / "TEXT" / "LEGITEXT0001"
    _write(
        code_dir / "texte" / "version" / "LEGITEXT0001.xml",
        _code_metadata("LEGITEXT0001", "Code civil"),
    )
    _write(
        code_dir / "texte" / "version" / "LEGITEXT0002.xml",
        _code_metadata("LEGITEXT0002", "Code de la consommation"),
    )
    _write(
        code_dir / "texte" / "version" / "LEGITEXT0003.xml",
        _code_metadata("LEGITEXT0003", "Code abrogé", state="ABROGE"),
    )
    _write(
        code_dir / "article" / "LEGI" / "ARTI" / "LEGIARTI0001.xml",
        _article("LEGIARTI0001", "LEGITEXT0001", "Titre article", "L1"),
    )
    _write(
        code_dir / "article" / "LEGI" / "ARTI" / "LEGIARTI0002.xml",
        _article("LEGIARTI0002", "LEGITEXT0002", "Titre article", "L1"),
    )
    _write(
        code_dir / "article" / "LEGI" / "ARTI" / "LEGIARTI0005.xml",
        _article(
            "LEGIARTI0005",
            "LEGITEXT0001",
            "Titre article",
            "L2",
            state="VIGUEUR_DIFF",
        ),
    )
    _write(
        code_dir / "article" / "LEGI" / "ARTI" / "LEGIARTI0003.xml",
        _article(
            "LEGIARTI0003",
            "LEGITEXT0001",
            "Titre article",
            "L3",
            start="2027-01-01",
            state="VIGUEUR_DIFF",
        ),
    )
    _write(
        code_dir / "article" / "LEGI" / "ARTI" / "LEGIARTI0004.xml",
        _article(
            "LEGIARTI0004",
            "LEGITEXT0003",
            "Code abrogé",
            "L3",
        ),
    )
    output = tmp_path / "processed" / "articles.jsonl"

    build(tmp_path / "source", output, as_of=date(2026, 1, 1))

    articles = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert {(article["code_title"], article["num"]) for article in articles} == {
        ("Code civil", "L1"),
        ("Code civil", "L2"),
        ("Code de la consommation", "L1"),
    }


def test_build_can_filter_one_code_by_canonical_title(tmp_path):
    root = tmp_path / "code_en_vigueur" / "LEGI"
    code_dir = root / "TEXT" / "LEGITEXT0001"
    _write(
        code_dir / "texte" / "version" / "LEGITEXT0001.xml",
        _code_metadata("LEGITEXT0001", "Code civil"),
    )
    _write(
        code_dir / "texte" / "version" / "LEGITEXT0002.xml",
        _code_metadata("LEGITEXT0002", "Code de la consommation"),
    )
    for index, code_id in enumerate(("LEGITEXT0001", "LEGITEXT0002"), start=1):
        _write(
            code_dir / "article" / "LEGI" / "ARTI" / f"LEGIARTI000{index}.xml",
            _article(f"LEGIARTI000{index}", code_id, "Titre article", "L1"),
        )
    output = tmp_path / "articles.jsonl"

    build(tmp_path, output, code_title="Code civil", as_of=date(2026, 1, 1))

    articles = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(articles) == 1
    assert articles[0]["code_title"] == "Code civil"
