from datetime import date

from evaluation.generate_all_codes_gold import select_articles

from legal_assistant256.RAG.parse import Article


def _article(article_id: str, section: str) -> Article:
    return Article(
        id=article_id,
        num=article_id.removeprefix("LEGIARTI"),
        code_title="Code civil",
        code_id="LEGITEXT1",
        path=["Livre I", section],
        state="VIGUEUR",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        text=(
            "Disposition juridique suffisamment longue pour le test de sélection de la source "
            f"{article_id}."
        ),
    )


def test_gold_article_sampling_is_deterministic_and_spreads_across_sections(tmp_path):
    source = tmp_path / "articles.jsonl"
    articles = [
        _article("LEGIARTI1", "Titre I"),
        _article("LEGIARTI2", "Titre I"),
        _article("LEGIARTI3", "Titre II"),
        _article("LEGIARTI4", "Titre III"),
    ]
    source.write_text(
        "".join(article.model_dump_json() + "\n" for article in articles),
        encoding="utf-8",
    )

    selected = select_articles(source, {"LEGITEXT1"}, date(2027, 1, 1), max_per_code=3)
    selected_again = select_articles(source, {"LEGITEXT1"}, date(2027, 1, 1), max_per_code=3)

    assert [article.id for article in selected["LEGITEXT1"]] == [
        article.id for article in selected_again["LEGITEXT1"]
    ]
    assert len({article.path[-1] for article in selected["LEGITEXT1"]}) == 3
