from pathlib import Path

from rag.extract import extract, extract_dir

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def pages(name):
    return {r["page"]: r["text"] for r in extract(SAMPLE / name)}


def test_pdf_pages_and_text():
    p = pages("sample_attendance.pdf")
    assert sorted(p) == [1, 2]  # 1-based page numbers
    assert "at least 75 percent" in p[1] and "Medical leave" not in p[1]
    assert "Medical leave" in p[2] and "at least 75 percent" not in p[2]


def test_second_pdf_page_two():
    assert "Re-evaluation" in pages("sample_exams.pdf")[2]


def test_txt_pages_split_on_form_feed():
    p = pages("sample_hostel.txt")
    assert sorted(p) == [1, 2]
    assert "Rs 42000" in p[1] and p[2].startswith("2.1 Electrical")


def test_records_carry_file_name():
    rows = extract(SAMPLE / "sample_exams.pdf")
    assert {r["file"] for r in rows} == {"sample_exams.pdf"}


def test_extract_dir_reads_all_supported_files_only(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.png").write_bytes(b"x")
    assert [(r["file"], r["page"]) for r in extract_dir(tmp_path)] == [("a.txt", 1)]


def test_extract_dir_skips_unreadable_files_and_names_them(tmp_path):
    (tmp_path / "ok.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    skipped = []
    assert [r["file"] for r in extract_dir(tmp_path, skipped)] == ["ok.txt"] and skipped == ["bad.pdf"]
