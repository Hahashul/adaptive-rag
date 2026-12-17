"""Contradiction detector on the made-up demo rulebooks (data/demo/conflicts). Local models only, no LLM.
Reports per question set: planted conflicts found, and false-alarm rate on the no-conflict controls.
Run: PYTHONPATH=. python scripts/eval_conflicts.py [--save]
"""
import csv
import json
import sys
import time

from rag.chunk import chunk
from rag.conflicts import find_conflicts
from rag.evaluate import ROOT
from rag.extract import extract_dir
from rag.index import build
from rag.search import search

DEMO = ROOT / "data" / "demo" / "conflicts"

if __name__ == "__main__":
    ix = build(chunk(extract_dir(DEMO)))
    find_conflicts(search(ix, "warm up", "hybrid", 5), "warm up")
    res, rows = {}, list(csv.DictReader(open(ROOT / "data" / "eval" / "conflicts_questions.csv", encoding="utf-8")))
    for r in rows:
        t = time.perf_counter()
        got = find_conflicts(search(ix, r["question"], "hybrid", 5), r["question"])
        ms = (time.perf_counter() - t) * 1000
        d = res.setdefault(r["set"], {"conflict_questions": 0, "found": 0, "control_questions": 0, "false_alarms": 0, "ms": []})
        if r["expect_conflict"] == "yes":
            d["conflict_questions"] += 1
            d["found"] += bool(got)
        else:
            d["control_questions"] += 1
            d["false_alarms"] += bool(got)
        d["ms"].append(ms)
        flag = "OK " if bool(got) == (r["expect_conflict"] == "yes") else "BAD"
        print(f"{flag} [{r['set']}] expect={r['expect_conflict']:<3} {r['question']}  -> {[c['reason'] for c in got]}")
    for s, d in res.items():
        d["false_alarm_rate"] = round(d["false_alarms"] / d["control_questions"], 2)
        d["mean_ms"] = round(sum(d.pop("ms")) / (d["conflict_questions"] + d["control_questions"]), 1)
    print(json.dumps(res))
    if "--save" in sys.argv:
        (ROOT / "data" / "eval" / "conflict_scores.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
