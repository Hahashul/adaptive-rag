from pathlib import Path

import pytest

from rag.articles import citation, split_articles

HDR = "THE CONSTITUTION OF  INDIA \n(Part {p}.\ufffdTitle) \n{n}\n"


def page(part, n, body):
    return HDR.format(p=part, n=n) + body


PAGES = [
    {"file": "c.pdf", "page": 1, "text": "Contents\n 14. Equality before law.\n 15. Prohibition."},  # table of contents: before start_page
    {"file": "c.pdf", "page": 2, "text": page("III", 9, "14. Equality before law.\ufffdThe State shall not deny to any person equality before the law.\n"
                                              "15. Prohibition of discrimination on grounds of\nreligion, race, caste, sex or place of birth.\ufffd(1) The State shall not discriminate.\n"
                                              "1. Subs. by the Constitution (First Amendment) Act, 1951, s. 2.\n")},
    {"file": "c.pdf", "page": 3, "text": page("III", 10, "(2) No citizen shall be subject to any disability.\n"
                                              "1[15A. New thing.\ufffdAn inserted article.]\n"
                                              "PART IV\nDIRECTIVE PRINCIPLES\n"
                                              "36. Definition.\ufffdIn this Part the State means the State.\n"
                                              "1\uf02a[38. Special provisions.\ufffd(1) Notwithstanding anything.\n")},
]


@pytest.fixture
def chunks():
    return split_articles(PAGES, start_page=2)


def by_article(chunks):
    return {c["article"]: c for c in chunks}


def test_one_chunk_per_article_with_part_title_and_page(chunks):
    a = by_article(chunks)
    assert list(a) == ["14", "15", "15A", "36", "38"]
    assert (a["14"]["part"], a["14"]["title"], a["14"]["page"]) == ("III", "Equality before law", 2)
    assert a["15"]["title"] == "Prohibition of discrimination on grounds of religion, race, caste, sex or place of birth"
    assert a["15A"]["page"] == 3 and a["15A"]["part"] == "III"


def test_part_changes_mid_page(chunks):
    assert by_article(chunks)["36"]["part"] == "IV" and by_article(chunks)["38"]["part"] == "IV"


def test_article_continues_across_pages_and_keeps_start_page(chunks):
    c = by_article(chunks)["15"]
    assert "(2) No citizen" in c["text"] and c["page"] == 2


def test_headers_page_numbers_footnotes_and_part_headings_are_stripped(chunks):
    text = " ".join(c["text"] for c in chunks)
    assert "THE CONSTITUTION OF" not in text and "Subs. by" not in text
    assert "DIRECTIVE PRINCIPLES" not in text and "Contents" not in text


def test_long_article_splits_with_overlap_and_keeps_metadata():
    body = "21. Big.\ufffd" + " ".join(f"w{i}" for i in range(500))
    out = split_articles([{"file": "c.pdf", "page": 5, "text": page("III", 1, body)}], start_page=1)
    assert len(out) > 1 and all(c["article"] == "21" and c["page"] == 5 for c in out)
    assert max(len(c["text"].split()) for c in out) <= 220
    assert out[0]["text"].split()[-40:] == out[1]["text"].split()[:40]


def test_omitted_articles_are_dropped():
    p = page("III", 1, "31. [Compulsory acquisition of property.].\ufffdOmitted by the Constitution (Forty-fourth Amendment) Act.\n32. Remedies.\ufffdThe right to move.\n")
    assert [c["article"] for c in split_articles([{"file": "c.pdf", "page": 1, "text": p}], start_page=1)] == ["32"]


def test_false_headings_out_of_order_are_ignored():
    p = page("III", 1, "20. Real.\ufffdText.\n1. Stray line.\ufffd noise\n21. Next.\ufffdMore.\n")
    assert [c["article"] for c in split_articles([{"file": "c.pdf", "page": 1, "text": p}], start_page=1)] == ["20", "21"]


def test_citation_format(chunks):
    c = by_article(chunks)["14"]
    assert citation(c) == "Article 14, Part III, p.2"
    assert citation({"file": "s.txt", "page": 4, "text": "x"}) == "s.txt p.4"


REAL = Path(__file__).resolve().parent.parent / "data" / "constitution" / "constitution_of_india.pdf"


@pytest.mark.skipif(not REAL.exists(), reason="Constitution PDF not downloaded")
def test_real_constitution_known_articles():
    from rag.extract import extract

    a = by_article(split_articles(extract(REAL)))
    assert len(a) >= 430
    assert (a["21"]["part"], a["21"]["title"]) == ("III", "Protection of life and personal liberty")
    assert a["370"]["part"] == "XXI" and a["370"]["title"].startswith("Temporary provisions")
    assert a["85"]["part"] == "V" and "dissolve the House of the People" in a["85"]["text"]
    assert a["395"]["part"] == "XXII"
    assert "[" not in a["21"]["title"]


def test_part_inserted_by_amendment_keeps_its_letter_part_iv_a():
    pages = [{"file": "c.pdf", "page": 2, "text": page("IV", 5, "50. Separation.\ufffdThe State shall separate the judiciary.\n"
                                                      "1[PART  IVA \n \nFUNDAMENTAL DUTIES \n51A. Fundamental duties.\ufffdIt shall be the duty of every citizen\n")}]
    a = by_article(split_articles(pages, start_page=2))
    assert (a["50"]["part"], a["51A"]["part"]) == ("IV", "IVA")
    assert citation(a["51A"]) == "Article 51A, Part IVA, p.2"
