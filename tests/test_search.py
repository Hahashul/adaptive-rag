import pytest

from rag.search import search

# (query, file, page): hand-labelled against the SAMPLE rulebook
DEV = [
    ("minimum attendance needed to sit for the end semester exam", "sample_attendance.pdf", 1),
    ("condonation fee for attendance shortage", "sample_attendance.pdf", 1),
    ("CS-302 laboratory attendance requirement", "sample_attendance.pdf", 1),
    ("medical certificate for leave", "sample_attendance.pdf", 2),
    ("on-duty leave for representing the institute in sports", "sample_attendance.pdf", 2),
    ("grade points for each letter grade", "sample_exams.pdf", 1),
    ("HU-101 Professional Ethics", "sample_exams.pdf", 1),
    ("fee for re-evaluation of answer script", "sample_exams.pdf", 2),
    ("maximum years to finish a four year programme", "sample_exams.pdf", 2),
    ("hostel security deposit refund", "sample_hostel.txt", 1),
    ("what time must students be back inside the hostel", "sample_hostel.txt", 1),
    ("which electrical appliances are banned in rooms", "sample_hostel.txt", 2),
    ("fine for smoking in the hostel", "sample_hostel.txt", 2),
]
METHODS = ["vector", "bm25", "hybrid"]


@pytest.mark.parametrize("method", METHODS)
def test_each_method_returns_five_ranked_chunks(index, method):
    for q, _, _ in DEV[:10]:
        r = search(index, q, method)
        assert len(r) == 5 and len({c["id"] for c in r}) == 5
        assert all({"file", "page", "text"} <= set(c) for c in r)


def hit_rate(index, method):
    hits = sum(any((c["file"], c["page"]) == (f, p) for c in search(index, q, method)) for q, f, p in DEV)
    return hits / len(DEV)


def test_hybrid_is_not_worse_than_the_better_single_method(index):
    assert hit_rate(index, "hybrid") >= max(hit_rate(index, "vector"), hit_rate(index, "bm25"))


def test_bm25_ranks_exact_code_first(index):
    top = search(index, "HU-101", "bm25")[0]
    assert (top["file"], top["page"]) == ("sample_exams.pdf", 1)


def test_vector_finds_paraphrase_without_shared_words(index):
    top = search(index, "how many lectures must I be present for before the finals", "vector")[0]
    assert top["file"] == "sample_attendance.pdf"


def test_unknown_method_raises(index):
    with pytest.raises(ValueError):
        search(index, "x", "magic")
