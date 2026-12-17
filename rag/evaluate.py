"""Stage 6: hit@5, MRR and response time for vector / bm25 / hybrid / adaptive (router picks per question),
plus "not found" accuracy on questions the documents cannot answer.

Run: python -m rag.evaluate [dev|test] [--rerank] [--answers] [--force]
Retrieval metrics never call an LLM. --answers adds the not-found check (needs a Gemini key; replies are cached
in data/eval/answer_cache.json so a repeat costs nothing). The test split is held out: it runs once, each run is
logged in data/eval/test_runs.log, and a further run needs --force.
"""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

from rag.answer import answer
from rag.search import search
from rag.spell import correct_query

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "data" / "eval" / "scores.json"
TEST_LOG = ROOT / "data" / "eval" / "test_runs.log"
ANSWER_CACHE = ROOT / "data" / "eval" / "answer_cache.json"
ROUTER_NOTE = ("Agreement with hand-written labels, not retrieval quality. Labels were set by question shape before looking at results "
               "and the router was not tuned to them; most misses are short conceptual questions labelled vector that the router sends to hybrid by design.")
FIXED = ("vector", "bm25", "hybrid")
METHODS = FIXED + ("adaptive",)


def load_questions(split: str, path=ROOT / "data" / "eval" / "questions.csv") -> list[dict]:
    """CSV columns: question, split, then article (e.g. 21 or 19;21 or NONE) or file+page as ground truth."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            art = (r.get("article") or "").strip()
            rows.append({
                "question": r["question"], "expect_found": art.upper() != "NONE",
                "articles": [a for a in art.split(";") if a] if art and art.upper() != "NONE" else None,
                "type": r.get("type") or None, "expected_method": r.get("expected_method") or None,
                "file": r.get("file") or None, "page": int(r["page"]) if (r.get("page") or "").isdigit() else None,
            })
    return rows


def _hit(c: dict, row: dict) -> bool:
    return c.get("article") in row["articles"] if row["articles"] else (c["file"], c["page"]) == (row["file"], row["page"])


def _adaptive(index, question, router, rerank):
    """The adaptive pipeline's retrieval step: fix spelling, route, search -> (corrected, route, chunks)."""
    q = correct_query(index, question)
    route = router.route(q) if hasattr(router, "route") else {"method": router(q), "strategy": None, "reason": "", "confidence": None}
    return q, route, search(index, q, route["method"], 10, rerank=rerank)


def _rank(chunks, row):
    return next((i for i, c in enumerate(chunks, 1) if _hit(c, row)), None)


def evaluate(index, rows, router, llm=None, rerank: bool = False, depth: int = 10) -> dict:
    search(index, "warm up", "vector")  # load the model and the spelling vocabulary before timing
    correct_query(index, "warm up")
    if rerank:
        search(index, "warm up", "vector", rerank=True)
    per_q = []
    for r in rows:
        q = {"question": r["question"], "type": r.get("type"), "expected_method": r.get("expected_method"), "ranks": {}, "ms_by": {}}
        for m in FIXED:
            t = time.perf_counter()
            got = search(index, r["question"], m, depth, rerank=rerank)
            q["ms_by"][m] = (time.perf_counter() - t) * 1000
            q["ranks"][m] = _rank(got, r)
        t = time.perf_counter()
        fixed_q, route, got = _adaptive(index, r["question"], router, rerank)
        q["ms_by"]["adaptive"] = (time.perf_counter() - t) * 1000
        q["ranks"]["adaptive"] = _rank(got, r)
        q.update(method=route["method"], strategy=route.get("strategy"), reason=route.get("reason"), confidence=route.get("confidence"),
                 corrected_query=fixed_q if fixed_q != r["question"] else None, ms=q["ms_by"]["adaptive"])
        q["rank"] = q["ranks"]["adaptive"] if r["expect_found"] else None
        q["hit"] = (q["rank"] is not None and q["rank"] <= 5) if r["expect_found"] else None
        per_q.append(q)
    ans = [(r, q) for r, q in zip(rows, per_q) if r["expect_found"]]

    def hit(rank):
        return rank is not None and rank <= 5

    out = {}
    for method in METHODS:
        ms = [q["ms_by"][method] for _, q in ans]
        ranks = [q["ranks"][method] for _, q in ans]
        out[method] = {
            "hit@5": sum(map(hit, ranks)) / len(ans),
            "mrr": sum(1 / k for k in ranks if k) / len(ans),
            "mean_ms": statistics.mean(ms),
            "p95_ms": sorted(ms)[max(0, int(0.95 * len(ms) + 0.999999) - 1)],  # nearest-rank p95
        }
    for q in per_q:
        del q["ms_by"]
    best = max(FIXED, key=lambda m: (out[m]["hit@5"], out[m]["mrr"]))
    out["adaptive_vs_best_fixed"] = {
        "best_fixed": best, "best_fixed_hit@5": out[best]["hit@5"], "best_fixed_mrr": out[best]["mrr"],
        "adaptive_hit@5": out["adaptive"]["hit@5"], "adaptive_mrr": out["adaptive"]["mrr"],
        "oracle_hit@5": sum(any(hit(q["ranks"][m]) for m in FIXED) for _, q in ans) / len(ans),  # best fixed method picked per question
        "oracle_mrr": sum(max((1 / q["ranks"][m] for m in FIXED if q["ranks"][m]), default=0) for _, q in ans) / len(ans),
    }
    by_type: dict = {}
    for _, q in ans:
        if q["type"]:
            by_type.setdefault(q["type"], []).append(q)
    out["by_type"] = {t: {"n": len(qs), **{m: sum(hit(q["ranks"][m]) for q in qs) / len(qs) for m in METHODS}} for t, qs in by_type.items()}
    labelled = [q for q in per_q if q["expected_method"]]
    if labelled:
        by_exp: dict = {}
        for q in labelled:
            d = by_exp.setdefault(q["expected_method"], {"n": 0, "correct": 0})
            d["n"] += 1
            d["correct"] += q["strategy"] == q["expected_method"]
        correct = sum(d["correct"] for d in by_exp.values())
        out["router_accuracy"] = {"accuracy": correct / len(labelled), "n": len(labelled), "correct": correct, "by_expected": by_exp, "note": ROUTER_NOTE}
    out["per_question"] = per_q
    unanswerable = [r for r in rows if not r["expect_found"] and r.get("type") != "chitchat"]
    if llm and unanswerable:
        ok = 0
        for r in unanswerable:
            q, route, chunks = _adaptive(index, r["question"], router, rerank)
            ok += not answer(q, chunks[:5], llm)["found"]
        out["not_found"] = {"accuracy": ok / len(unanswerable), "n": len(unanswerable)}
    return out


def table(res: dict) -> str:
    lines = [f"{'method':<9}{'hit@5':>7}{'MRR':>7}{'mean ms':>9}{'p95 ms':>8}"]
    lines += [f"{m:<9}{res[m]['hit@5']:>7.2f}{res[m]['mrr']:>7.2f}{res[m]['mean_ms']:>9.1f}{res[m]['p95_ms']:>8.1f}" for m in METHODS if m in res]
    if "adaptive_vs_best_fixed" in res:
        a = res["adaptive_vs_best_fixed"]
        lines.append(f"adaptive vs best fixed ({a['best_fixed']}): hit@5 {a['adaptive_hit@5']:.2f} vs {a['best_fixed_hit@5']:.2f}, MRR {a['adaptive_mrr']:.2f} vs {a['best_fixed_mrr']:.2f}; per-question oracle hit@5 {a['oracle_hit@5']:.2f}")
    if "router_accuracy" in res:
        ra = res["router_accuracy"]
        lines.append(f"router accuracy: {ra['accuracy']:.2f} ({ra['correct']}/{ra['n']}) " + ", ".join(f"{k} {v['correct']}/{v['n']}" for k, v in ra["by_expected"].items()))
    if "by_type" in res:
        lines.append(f"{'hit@5 by type':<14}{'n':>3}" + "".join(f"{m:>9}" for m in METHODS))
        lines += [f"{t:<14}{v['n']:>3}" + "".join(f"{v[m]:>9.2f}" for m in METHODS) for t, v in res["by_type"].items()]
    if "not_found" in res:
        lines.append(f"not-found accuracy: {res['not_found']['accuracy']:.2f} on {res['not_found']['n']} questions")
    return "\n".join(lines)


def check_test_run(split: str, force: bool = False, log=TEST_LOG) -> None:
    """The test split is held out: refuse a further run (SystemExit) unless forced; every allowed run is logged with a timestamp."""
    log = Path(log)
    if split == "test" and not force and log.exists() and log.read_text(encoding="utf-8").strip():
        raise SystemExit(f"The test split was already run (see {log}). Running it again tunes to the test set; use --force only if you must.")
    if split == "test":
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%S") + "\ttest\t" + ("forced run" if force else "first run") + "\n")


def save_scores(split: str, res: dict, path=SCORES) -> None:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "not_found" not in res and "not_found" in data.get(split, {}):
        res["not_found"] = data[split]["not_found"]  # the LLM check runs once; a retrieval-only rerun keeps it
    data[split] = res
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_scores(path=SCORES) -> dict:
    """Latest saved evaluation: {"dev": {method: {hit@5, mrr, mean_ms, p95_ms}, "not_found": {...}}, "test": ...} or {}."""
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


if __name__ == "__main__":
    from rag.chunk import chunk
    from rag.extract import extract_dir
    from rag.index import build
    from rag.router import Router

    split = next((a for a in sys.argv[1:] if a in ("dev", "test")), "dev")
    check_test_run(split, "--force" in sys.argv)
    router = Router()
    llm = None
    if "--answers" in sys.argv:
        from rag.llm import _key, cached, call

        _key()
        llm = cached(call, ANSWER_CACHE)  # only for the not-found check; routing stays rules-only so adaptive timing is honest
    else:
        print("(retrieval only, no LLM calls: not-found check skipped; add --answers for it)")
    rows = load_questions(split)
    res = evaluate(build(chunk(extract_dir(ROOT / "data" / "constitution"))), rows, router, llm, rerank="--rerank" in sys.argv)
    res["router"] = {"unruled": router.unruled, "llm_calls": router.llm_calls}
    print(f"{split} set, {len(rows)} questions (timing varies per run; hit@5 and MRR do not)")
    print(table(res))
    print(f"router: {router.unruled} questions no rule decided; LLM calls: {router.llm_calls}")
    if "--no-save" not in sys.argv:
        save_scores(split, res)
