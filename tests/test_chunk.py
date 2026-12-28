from datetime import date

from legal_assistant256.RAG.chunk import chunk_article
from legal_assistant256.RAG.parse import Article


def art(text):
    return Article(
        id="LEGIARTI1",
        num=" l221-18 ",
        code_title="Code de la consommation",
        code_id="LEGITEXT1",
        path=["Partie législative", "Livre II"],
        state="VIGUEUR",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        text=text,
    )


def test_short_article_is_one_chunk_with_header():
    (c,) = chunk_article(art("Le délai est de 14 jours."))
    assert c.num == "L221-18" and c.id == "LEGIARTI1#0"
    assert c.embed_text.startswith("Code de la consommation, art. L221-18")
    assert c.valid_from == date(2020, 1, 1) and c.valid_to is None


def test_long_article_splits_without_losing_text():
    lines = [f"{i}° " + "x" * 100 for i in range(1, 40)]
    chunks = chunk_article(art("\n".join(lines)), max_chars=500)
    assert len(chunks) > 1
    assert "\n".join(c.text for c in chunks) == "\n".join(lines)
    assert all("art. L221-18" in c.embed_text for c in chunks)
    assert [c.part for c in chunks] == list(range(len(chunks)))


def test_empty_text_gives_no_chunks():
    assert chunk_article(art("")) == []


def test_liminaire_keeps_its_name():
    a = art("Pour l'application du présent code, on entend par : ...")
    a.num = "liminaire"
    (c,) = chunk_article(a)
    assert c.num == "liminaire"
    assert c.embed_text.startswith("Code de la consommation, article liminaire")


def test_annexes_are_not_indexed():
    a = art("FICHE D'INFORMATION STANDARDISÉE ...")
    a.num = "Annexe à l'article R313-4"
    assert chunk_article(a) == []
