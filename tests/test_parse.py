# tests/test_parse.py
from datetime import date

from legal_assistant256.RAG.parse import parse_article

XML = """\
<ARTICLE>
  <META>
    <META_COMMUN><ID>LEGIARTI123</ID></META_COMMUN>
    <META_SPEC><META_ARTICLE>
      <NUM>L110-1</NUM>
      <ETAT>MODIFIE</ETAT>
      <DATE_DEBUT>2000-01-01</DATE_DEBUT>
      <DATE_FIN>2009-11-01</DATE_FIN>
    </META_ARTICLE></META_SPEC>
  </META>
  <CONTEXTE><TEXTE cid="LEGITEXT123">
    <TITRE_TXT>Code de commerce</TITRE_TXT>
    <TITRE_TM>TITRE Ier</TITRE_TM>
  </TEXTE></CONTEXTE>
  <BLOC_TEXTUEL>
    <CONTENU>La loi répute actes de commerce<br/>10° Entre toutes personnes</CONTENU>
  </BLOC_TEXTUEL>
  <NOTA><CONTENU>Note de test.</CONTENU></NOTA>
</ARTICLE>
""".encode()


def test_parse_sample():
    a = parse_article(XML)
    assert (a.num, a.state, a.code_title) == ("L110-1", "MODIFIE", "Code de commerce")
    assert a.path[-1].startswith("TITRE Ier")
    assert a.text.startswith("La loi répute actes de commerce")
    assert "<br" not in a.text and "10° Entre toutes personnes" in a.text
    assert a.valid_to == date(2009, 11, 1)


def test_open_ended_date_becomes_none():
    a = parse_article(XML.replace(b"<DATE_FIN>2009-11-01", b"<DATE_FIN>2999-01-01"))
    assert a.valid_to is None
