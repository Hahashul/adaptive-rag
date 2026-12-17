from pathlib import Path


from rag.conflicts import find_conflicts, numbers

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo" / "conflicts"


def ch(i, file, text, page=1):
    return {"id": i, "file": file, "page": page, "text": text}


same_topic = lambda sents: [[1.0, 0.0]] * len(sents)  # noqa: E731  every sentence "on the same topic"
never = lambda pairs: [0.0] * len(pairs)  # noqa: E731


def test_numbers_are_parsed_with_units():
    assert numbers("at least 75 percent of classes") == {"percent": {75.0}}
    assert numbers("gates close at 10 pm, open 6 am") == {"time": {22.0, 6.0}}
    assert numbers("costs Rs 1,000") == {"money": {1000.0}}


def test_different_limits_on_the_same_topic_are_a_conflict_with_both_sides_and_exact_spans():
    a = ch(1, "old.txt", "1. Attendance Students must attend at least 75 percent of classes.", 2)
    b = ch(2, "new.txt", "Students need at least 65 percent attendance in classes.", 5)
    [c] = find_conflicts([a, b], None, never, same_topic)
    assert "75 percent" in c["reason"] and "65 percent" in c["reason"]
    assert (c["a"]["file"], c["a"]["page"], c["b"]["file"], c["b"]["page"]) == ("old.txt", 2, "new.txt", 5)
    for side, chunk in ((c["a"], a), (c["b"], b)):
        s = side["span"]
        assert chunk["text"][s["start"]:s["end"]] == s["text"] and "percent" in s["text"]


def test_equal_numbers_are_not_a_conflict_even_if_nli_says_so():
    a = ch(1, "a.txt", "The re-evaluation fee is Rs 1000 per paper.")
    b = ch(2, "b.txt", "Re-evaluation of a paper costs Rs 1000.")
    assert find_conflicts([a, b], None, lambda p: [0.99] * len(p), same_topic) == []


def test_different_topics_are_never_compared():
    a = ch(1, "a.txt", "The pass mark in every course is 40 percent.")
    b = ch(2, "b.txt", "Students need at least 65 percent attendance.")
    other = lambda sents: [[1.0, 0.0], [0.0, 1.0]]  # noqa: E731
    assert find_conflicts([a, b], None, lambda p: [0.99] * len(p), other) == []


def test_nli_decides_when_there_are_no_numbers():
    a = ch(1, "a.txt", "Mobile phones are not allowed inside the library.")
    b = ch(2, "b.txt", "Mobile phones are allowed inside the library on silent mode.")
    [c] = find_conflicts([a, b], None, lambda p: [0.95] * len(p), same_topic)
    assert c["reason"].startswith("statements contradict") and c["score"] == 0.95
    assert find_conflicts([a, b], None, never, same_topic) == []


def test_year_or_edition_numbers_are_not_a_conflict():
    a = ch(1, "a.txt", "Student Rulebook 2023 for all campuses.")
    b = ch(2, "b.txt", "Student Rulebook 2024 for all campuses.")
    assert find_conflicts([a, b], None, lambda p: [0.99] * len(p), same_topic) == []


def test_sentences_of_one_passage_are_not_compared_with_each_other():
    a = ch(1, "a.txt", "Gates close at 10 pm on weekdays. Gates close at 11 pm on weekends.")
    assert find_conflicts([a], None, lambda p: [0.99] * len(p), same_topic) == []


def test_demo_rulebooks_with_the_real_local_models():
    """Real local NLI + embeddings (no Gemini). Calibration questions: all right. Held-out: no false alarm on any control
    (one held-out conflict is missed today, see data/eval/conflict_scores.json)."""
    import csv

    from rag.chunk import chunk
    from rag.extract import extract_dir
    from rag.index import build
    from rag.search import search

    ix = build(chunk(extract_dir(DEMO)))
    for row in csv.DictReader(open(DEMO.parents[1] / "eval" / "conflicts_questions.csv", encoding="utf-8")):
        got = find_conflicts(search(ix, row["question"], "hybrid", 5), row["question"])
        if row["set"] == "calib" or row["expect_conflict"] == "no":
            assert bool(got) == (row["expect_conflict"] == "yes"), (row["question"], [c["reason"] for c in got])
