from rag import corrective
from rag.corrective import corrective_search, grade, keywords


def fake_scorer(good: str):
    """Scores 5 for a chunk whose text contains `good`, -9 otherwise."""
    return lambda pairs: [5.0 if good in t else -9.0 for _, t in pairs]


def test_strong_first_try_passes_without_retries(index):
    chunks, trace = corrective_search(index, "Re-evaluation fee Rs 1000", "bm25", scorer=fake_scorer("Re-evaluation"))
    assert chunks and [t["verdict"] for t in trace] == ["pass"] and trace[0]["method"] == "bm25" and trace[0]["attempt"] == 1


def test_weak_result_is_retried_with_another_method_then_a_rewritten_query_then_refused(index):
    chunks, trace = corrective_search(index, "What is the fee for parking a helicopter?", "bm25", scorer=fake_scorer("@@never@@"))
    assert chunks == []
    assert [t["method"] for t in trace] == ["bm25", "hybrid", "hybrid"] and len(trace) == 3  # max 2 retries
    assert trace[2]["query"] == "fee parking helicopter"
    assert [t["verdict"] for t in trace] == ["weak", "weak", "refuse"]
    assert all({"attempt", "method", "query", "score", "verdict"} <= set(t) for t in trace)


def test_a_retry_that_finds_good_chunks_is_used(index):
    calls = []

    def scorer(pairs):
        calls.append(1)
        return [-9.0] * len(pairs) if len(calls) == 1 else [5.0] * len(pairs)

    chunks, trace = corrective_search(index, "hostel security deposit", "vector", scorer=scorer)
    assert chunks and [t["verdict"] for t in trace] == ["weak", "pass"] and trace[1]["method"] == "hybrid"


def test_greeting_is_not_searched_or_graded(index):
    assert corrective_search(index, "Hello", "none", scorer=lambda p: 1 / 0) == ([], [])


def test_comparison_needs_every_part_covered():
    chunks = [{"file": "a", "page": 1, "text": "dogs bark"}]
    both = lambda pairs: [5.0 if p.split()[-1] in t or "dogs" in p else -9.0 for p, t in pairs]
    assert grade("dogs vs cats", chunks, both) == -9.0  # "cats" is not covered
    assert grade("dogs bark", chunks, both) == 5.0
    assert grade("x", [], both) == float("-inf")


def test_keywords_drops_question_words_and_keeps_numbers():
    assert keywords("What does Article 21 say about the right to life?") == "Article 21 right life"
    assert keywords("what is it?") == "what is it?"  # nothing left: keep the question
    assert corrective.THRESHOLD < 0
