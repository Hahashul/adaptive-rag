"""Pick the corrective-retrieval threshold on the DEV split only (never test). No LLM calls.

Before = adaptive retrieval as shipped; after = adaptive + corrective_search at each threshold.
Not-found here is retrieval-level: an unanswerable question counts as refused when corrective returns no chunks.
Run: PYTHONPATH=. python scripts/calibrate_corrective.py [--save]
"""
import json
import statistics
import sys
import time

from rag import corrective
from rag.evaluate import ROOT, _rank, load_questions
from rag.library import get_index
from rag.router import Router
from rag.search import search
from rag.spell import correct_query

THRESHOLDS = [float(a) for a in sys.argv[1:] if a.lstrip('-').replace('.', '').isdigit()] or [-8, -6, -5, -4, -3, -2, -1, 0]


def run(ix, rows, threshold=None):
    router, out = Router(), []
    for r in rows:
        if r.get("type") == "chitchat":
            continue
        t = time.perf_counter()
        q = correct_query(ix, r["question"])
        method = router(q)
        if threshold is None:
            chunks, trace = search(ix, q, method, 10), []
        else:
            chunks, trace = corrective.corrective_search(ix, q, method, k=10, threshold=threshold)
        out.append({"r": r, "rank": _rank(chunks, r) if r["expect_found"] else None, "refused": not chunks, "ms": (time.perf_counter() - t) * 1000,
                    "retries": max(len(trace) - 1, 0)})
    ans = [o for o in out if o["r"]["expect_found"]]
    nf = [o for o in out if not o["r"]["expect_found"]]
    return {"threshold": threshold, "hit@5": sum(bool(o["rank"] and o["rank"] <= 5) for o in ans) / len(ans),
            "mrr": sum(1 / o["rank"] for o in ans if o["rank"]) / len(ans),
            "answerable_refused": sum(o["refused"] for o in ans), "n_answerable": len(ans),
            "not_found_refused": sum(o["refused"] for o in nf), "n_not_found": len(nf),
            "mean_ms": statistics.mean(o["ms"] for o in out), "retried": sum(o["retries"] > 0 for o in out)}


if __name__ == "__main__":
    ix = get_index("Constitution of India")
    rows = load_questions("dev")
    corrective.grade("warm up", search(ix, "warm up", "vector"))
    res = [run(ix, rows)] + [run(ix, rows, t) for t in THRESHOLDS]
    print(f"{'threshold':>9} {'hit@5':>6} {'MRR':>5} {'ans refused':>11} {'nf refused':>10} {'retried':>7} {'ms':>6}")
    for x in res:
        print(f"{str(x['threshold'] if x['threshold'] is not None else 'before'):>9} {x['hit@5']:>6.2f} {x['mrr']:>5.2f} "
              f"{x['answerable_refused']:>5}/{x['n_answerable']:<5} {x['not_found_refused']:>4}/{x['n_not_found']:<5} {x['retried']:>7} {x['mean_ms']:>6.1f}")
    if "--save" in sys.argv:
        (ROOT / "data" / "eval" / "corrective_dev.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
