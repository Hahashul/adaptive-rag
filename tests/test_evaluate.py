import json

from rag.evaluate import evaluate, load_questions, save_scores, table
from rag.router import Router

SAMPLE_QS = "data/sample/questions.csv"
HIT = {"question": "HU-101 Professional Ethics", "file": "sample_exams.pdf", "page": 1, "articles": None, "expect_found": True}
MISS = {**HIT, "file": "nope.pdf", "page": 9}


def test_load_questions_filters_split_and_reads_columns():
    dev, test = load_questions("dev", SAMPLE_QS), load_questions("test", SAMPLE_QS)
    assert len(dev) == 22 and len(test) == 8
    assert isinstance(dev[0]["page"], int) and dev[0]["expect_found"] is True


def test_constitution_questions_are_labelled_with_type_and_expected_method():
    dev, test = load_questions("dev"), load_questions("test")
    assert len(dev) >= 40 and len(test) >= 18
    nf = [r for r in dev + test if not r["expect_found"]]
    assert sum(r["type"] == "not_found" for r in nf) >= 14 and all(r["articles"] is None for r in nf)
    assert all(r["type"] and (r["expected_method"] in ("keyword", "vector", "hybrid", "decompose", "none") or r["type"] == "not_found") for r in dev + test)
    assert {"article", "keyword", "concept", "comparison", "multipart", "not_found", "chitchat"} <= {r["type"] for r in dev}
    multi = [r for r in dev + test if r["articles"] and len(r["articles"]) > 1]
    assert multi and all(len(set(r["articles"])) == len(r["articles"]) for r in multi)


def test_adaptive_report_has_router_accuracy_by_type_best_fixed_and_per_question(index):
    rows = [{**HIT, "type": "keyword", "expected_method": "keyword"},
            {**HIT, "question": "Re-evaluation fee", "type": "concept", "expected_method": "vector"},
            {**HIT, "question": "Hello!", "file": None, "page": None, "expect_found": False, "type": "chitchat", "expected_method": "none"}]
    res = evaluate(index, rows, Router())
    assert res["router_accuracy"]["n"] == 3 and 0 <= res["router_accuracy"]["accuracy"] <= 1
    assert res["router_accuracy"]["by_expected"]["none"] == {"n": 1, "correct": 1}
    assert set(res["by_type"]) == {"keyword", "concept"} and set(res["by_type"]["keyword"]) == {"n", "vector", "bm25", "hybrid", "adaptive"}
    assert set(res["adaptive_vs_best_fixed"]) >= {"best_fixed", "best_fixed_hit@5", "best_fixed_mrr", "adaptive_hit@5", "adaptive_mrr", "oracle_hit@5"}
    pq = res["per_question"]
    assert [q["question"] for q in pq] == [r["question"] for r in rows]
    assert {"hit", "rank", "method", "strategy", "ms", "expected_method", "type", "reason", "confidence"} <= set(pq[0])
    assert pq[0]["hit"] is True and pq[0]["rank"] == 1 and pq[2]["method"] == "none" and pq[2]["hit"] is None


def test_metrics_on_one_hit_and_one_miss(index):
    res = evaluate(index, [HIT, MISS], Router())
    for m in ("vector", "bm25", "hybrid", "adaptive"):
        assert set(res[m]) == {"hit@5", "mrr", "mean_ms", "p95_ms"}
    assert res["bm25"]["hit@5"] == 0.5
    assert res["bm25"]["mrr"] == 0.5  # rank 1 for the hit (1/1), 0 for the miss: (1 + 0) / 2


def test_article_ground_truth_counts_any_listed_article(chunks, index):
    row = {"question": "Re-evaluation fee", "file": None, "page": None, "articles": ["1", "2"], "expect_found": True}
    assert evaluate(index, [row], Router())["bm25"]["hit@5"] == 0.0  # sample chunks have no article numbers


def test_same_numbers_on_two_runs(index):
    rows = load_questions("dev", SAMPLE_QS)
    a, b = evaluate(index, rows, Router()), evaluate(index, rows, Router())
    for m in ("vector", "bm25", "hybrid", "adaptive"):
        assert (a[m]["hit@5"], a[m]["mrr"]) == (b[m]["hit@5"], b[m]["mrr"])


def test_not_found_accuracy_uses_only_unanswerable_questions(index):
    rows = [HIT, {**HIT, "question": "Who won IPL 2020?", "file": None, "page": None, "expect_found": False}]
    res = evaluate(index, rows, Router(), llm=lambda p: "NOT_FOUND")
    assert res["not_found"] == {"accuracy": 1.0, "n": 1}
    res = evaluate(index, rows, Router(), llm=lambda p: "Rs 1000 [sample_exams.pdf p.2].")
    assert res["not_found"]["accuracy"] == 0.0
    assert res["bm25"]["hit@5"] == 1.0  # the unanswerable row does not count against retrieval


def test_table_has_a_row_per_method_and_save_scores_roundtrips(index, tmp_path):
    res = evaluate(index, [HIT], Router())
    t = table(res)
    assert all(m in t for m in ("vector", "bm25", "hybrid", "adaptive"))
    p = tmp_path / "s.json"
    save_scores("dev", res, p)
    save_scores("test", res, p)
    assert set(json.loads(p.read_text())) == {"dev", "test"}


def test_test_split_runs_once_and_every_run_is_logged(tmp_path):
    import pytest

    from rag.evaluate import check_test_run

    log = tmp_path / "test_runs.log"
    check_test_run("dev", log=log)  # dev may be rerun freely and is not logged
    assert not log.exists()
    check_test_run("test", log=log)
    assert len(log.read_text().splitlines()) == 1 and "\ttest\t" in log.read_text()
    with pytest.raises(SystemExit, match="already run"):
        check_test_run("test", log=log)
    check_test_run("test", force=True, log=log)
    assert len(log.read_text().splitlines()) == 2 and "forced" in log.read_text()


def test_retrieval_only_rerun_keeps_the_earlier_not_found_score(tmp_path):
    from rag.evaluate import load_scores, save_scores

    p = tmp_path / "s.json"
    save_scores("dev", {"hybrid": {}, "not_found": {"accuracy": 1.0, "n": 3}}, p)
    save_scores("dev", {"hybrid": {"hit@5": 0.5}}, p)
    assert load_scores(p)["dev"]["not_found"] == {"accuracy": 1.0, "n": 3} and load_scores(p)["dev"]["hybrid"] == {"hit@5": 0.5}
