import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("compare_systems", Path(__file__).resolve().parent.parent / "scripts" / "compare_systems.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

FEE = {"question": "What is the re-evaluation fee?", "articles": None, "file": "sample_exams.pdf", "page": 2, "expect_found": True, "type": "keyword"}
NF = {"question": "Who won the 2020 football world cup?", "articles": None, "file": None, "page": None, "expect_found": False, "type": "not_found"}
PAGES = {"21": {42, 43}}


def mock_llm(calls):
    def llm(p):
        calls.append(p)
        if "Constitution of India in 2-4" in p:  # LLM alone: answers everything, with an invented citation
            return "It is Rs 500 [Article 999, p.3]."
        return "Fee is Rs 1000 [sample_exams.pdf p.2]." if "re-evaluation" in p.lower() and "fee" in p.lower() else "NOT_FOUND"

    return llm


def test_judge_counts_correct_wrong_made_up_and_refusals():
    art = {"question": "q", "articles": ["21"], "file": None, "page": None, "expect_found": True}
    assert cs.judge(art, {"answer": "Life [Article 21, Part III, p.42].", "found": True}, PAGES)["correct"]
    j = cs.judge(art, {"answer": "Life [Article 21, p.300] and [Article 999].", "found": True}, PAGES)
    assert j["made_up_citations"] == 2 and j["correct"] and not j["wrong"]
    j = cs.judge(art, {"answer": "Not found.", "found": False}, PAGES)
    assert j["false_refusal"] and not j["wrong"]
    nf = {**art, "articles": None, "expect_found": False}
    assert cs.judge(nf, {"answer": "x", "found": False}, PAGES)["correct_refusal"]
    assert cs.judge(nf, {"answer": "Yes [Article 21, p.42].", "found": True}, PAGES)["wrong"]


def test_run_is_resumable_cached_and_limited_to_what_is_left(index, tmp_path):
    calls, path = [], tmp_path / "dev.jsonl"
    rows = [FEE, NF]
    assert cs.estimate(rows, {}, index) <= 6
    res = cs.summary(cs.run(rows, index, mock_llm(calls), path))
    assert res["llm_only"]["wrong"] == 2 and res["llm_only"]["correct_refusal"] == 0 and res["llm_only"]["made_up_citations"] == 2  # Article 999 is invented
    assert res["vector_rag"]["correct"] == 1 and res["ours"]["correct"] == 1
    assert res["ours"]["correct_refusal"] == 1
    n = len(calls)
    assert len(path.read_text().splitlines()) == 6
    cs.run(rows, index, mock_llm(calls), path)  # rerun: everything is done, no calls
    assert len(calls) == n and cs.estimate(rows, cs.load_done(path), index) == 0


def test_a_model_error_stops_the_run_and_keeps_finished_work(index, tmp_path):
    path = tmp_path / "dev.jsonl"

    def busy(p):
        raise RuntimeError("429")

    cs.run([FEE], index, lambda p: "NOT_FOUND", path, systems=("llm_only",))
    cs.run([FEE], index, busy, path)
    assert [json.loads(l)["system"] for l in path.read_text().splitlines()] == ["llm_only"]
