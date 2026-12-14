import csv
from pathlib import Path

from rag.router import Router

QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "sample" / "questions.csv"


def dev_rows():
    return [r for r in csv.DictReader(QUESTIONS.open(encoding="utf-8")) if r["split"] == "dev"]


def test_rules_pick_bm25_for_codes_numbers_and_quotes():
    r = Router()
    assert r("Attendance for CS-302") == "bm25"
    assert r("What does clause 1.4 say?") == "bm25"
    assert r('Find "detained" students') == "bm25"
    assert r.llm_calls == 0


def test_rule_picks_vector_for_long_conceptual_question():
    r = Router()
    assert r("Why is a student detained when attendance falls below 65 percent?") == "vector"
    assert r.llm_calls == 0


def test_llm_is_asked_only_when_no_rule_fires_and_calls_are_counted():
    asked = []
    r = Router(llm=lambda p: asked.append(p) or "vector")
    assert r("Hostel security deposit") == "vector"
    assert r("Attendance for CS-302") == "bm25"
    assert len(asked) == 1 and r.llm_calls == 1


def test_bad_or_missing_llm_answer_falls_back_to_hybrid():
    assert Router()("Hostel security deposit") == "hybrid"
    assert Router(llm=lambda p: "banana")("Hostel security deposit") == "hybrid"

    def boom(p):
        raise RuntimeError("api down")

    assert Router(llm=boom)("Hostel security deposit") == "hybrid"


def test_router_accuracy_on_hand_labelled_dev_questions():
    rows = dev_rows()
    r = Router(llm=lambda p: "hybrid")
    correct = sum(r(row["question"]) == row["route"] for row in rows)
    assert correct / len(rows) >= 0.9
    assert r.llm_calls == 11  # hand count: 11 dev questions have no rule that fires


def test_article_numbers_go_to_keyword_search():
    r = Router()
    for q in ("What does Article 21 protect?", "Article 370", "What is Art. 51A?", "explain articles 14 and 15 in detail please now"):
        assert r(q) == "bm25" or r(q) == "compare", q
    assert r("What does Article 21 protect?") == "bm25" and r("Article 51A") == "bm25"
    assert r.llm_calls == 0 and r.unruled == 0


def test_comparison_questions_are_routed_to_compare():
    r = Router()
    assert r("Art 19 vs 21") == r("Compare Article 14 and Article 15") == r("What is the difference between the Lok Sabha and the Rajya Sabha?") == "compare"


def test_unruled_questions_are_counted_even_without_an_llm():
    r = Router()
    assert r("Hostel security deposit") == "hybrid" and r.unruled == 1 and r.llm_calls == 0


def test_route_returns_method_reason_and_confidence():
    r = Router()
    for q, method in [("What does Article 21 protect?", "bm25"), ("Art 19 vs 21", "compare"), ("Hello!", "none"),
                      ("Freedom of religion", "hybrid"), ("Why is a student detained when attendance falls below 65 percent?", "vector")]:
        got = r.route(q)
        assert got["method"] == method and got["reason"] and 0 < got["confidence"] <= 1, (q, got)
    assert r.route("Article 21")["confidence"] > r.route("Freedom of religion")["confidence"]


def test_chit_chat_needs_no_retrieval_but_questions_do():
    r = Router()
    for q in ("Hi", "Hello there!", "Thanks, that helps", "Who are you?", "Good morning"):
        assert r(q) == "none", q
    assert r("Who appoints the Prime Minister?") != "none" and r("Thanks Article 21") != "none"


def test_multi_part_questions_are_decomposed():
    r = Router()
    assert r("Who appoints the Attorney General and what is the minimum age to become President?") == "compare"
    assert r("How is the Vice-President elected? What is the term of the Lok Sabha?") == "compare"
    assert r("What is a Money Bill?") != "compare"
