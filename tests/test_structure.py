import pytest
from reportlab.pdfgen import canvas

from rag.articles import citation
from rag.chunk import chunk
from rag.extract import extract
from rag.structure import split_structured

LONG = " ".join(f"word{i}" for i in range(450))


def rows(text, file="handbook.txt", page=1):
    return [{"file": file, "page": page, "text": text}]


def test_numbered_clauses_become_chunks_with_section_labels_and_citations():
    text = ("Student Handbook\n4.1 Attendance\nStudents need 75 percent attendance in every course.\n"
            "4.2 Medical Leave\nMedical leave needs a certificate from a doctor.\n4.3 Fees\nFees are due in July.")
    got = split_structured(rows(text))
    assert [c["label"] for c in got if c["label"]] == ["Section 4.1", "Section 4.2", "Section 4.3"]
    c = next(c for c in got if c['label'] == 'Section 4.2')
    assert c["title"] == "Medical Leave" and "certificate" in c["text"] and "Fees" not in c["text"]
    assert citation(c) == "handbook.txt, Section 4.2, p.1"


def test_chapter_section_article_words_and_markdown_headings_are_detected():
    text = "# Overview\nThis guide explains the rules.\nChapter 3: Admissions\nApply before May.\nArticle 12 Refunds\nRefunds take ten days.\nSection 5 - Hostel\nRooms are shared."
    labels = [c["label"] for c in split_structured(rows(text, "g.md")) if c["label"]]
    assert labels == ["Overview", "Chapter 3", "Article 12", "Section 5"]


def test_long_sections_are_windowed_keeping_label_and_start_page():
    got = split_structured([{"file": "a.txt", "page": 1, "text": "1.1 Intro\nshort"}, {"file": "a.txt", "page": 2, "text": f"1.2 Big\n{LONG}\n1.3 End\nlast"}])
    big = [c for c in got if c["label"] == "Section 1.2"]
    assert len(big) >= 3 and all(len(c["text"].split()) <= 205 for c in big)
    assert {c["page"] for c in big} == {2}
    assert big[0]["text"].split()[-40:] == big[1]["text"].split()[:40]  # 40-word overlap


def test_page_of_a_chunk_is_the_page_it_starts_on():
    got = split_structured([{"file": "a.txt", "page": 1, "text": "1.1 One\nfirst body"}, {"file": "a.txt", "page": 2, "text": "1.2 Two\nsecond body\n1.3 Three\nthird"}])
    assert [(c["label"], c["page"]) for c in got] == [("Section 1.1", 1), ("Section 1.2", 2), ("Section 1.3", 2)]


def test_documents_without_structure_return_none_so_the_window_fallback_is_used():
    assert split_structured(rows("Just a paragraph of plain prose. " * 30)) is None
    assert split_structured(rows("1.1 Only one heading\nand body text here")) is None  # fewer than 3 headings
    plain = chunk(rows("Plain prose without headings. " * 80, "plain.txt"))
    assert plain and all(c.get("label") is None for c in plain) and citation(plain[0]) == "plain.txt p.1"


def test_chunk_picks_the_structured_path_per_file():
    text = "1.1 Alpha rules\nalpha text\n1.2 Beta rules\nbeta text\n1.3 Gamma rules\ngamma text"
    got = chunk(rows(text, "s.txt") + rows("Plain prose. " * 50, "p.txt"))
    assert {c["file"] for c in got if c.get("label")} == {"s.txt"} and [c["id"] for c in got] == list(range(len(got)))


def test_markdown_files_are_read_as_text(tmp_path):
    f = tmp_path / "n.md"
    f.write_text("# Title\nbody", encoding="utf-8")
    assert extract(f)[0]["text"].startswith("# Title")


def test_scanned_pdf_and_empty_text_file_give_a_clear_error(tmp_path):
    pdf = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(pdf))
    c.showPage()
    c.save()
    with pytest.raises(ValueError, match=r"No readable text \(scanned PDF\)"):
        extract(pdf)
    (tmp_path / "e.txt").write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        extract(tmp_path / "e.txt")
