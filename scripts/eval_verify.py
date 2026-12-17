"""Precision/recall of sentence verification on data/eval/verify_pairs.csv (hand-labelled, 18 supported + 17 unsupported).
Each sentence is checked against every chunk of its article plus the chunks of the next article (a distractor). No LLM.
Run: PYTHONPATH=. python scripts/eval_verify.py [--save]
"""
import csv
import json
import sys
import time

from rag.evaluate import ROOT
from rag.library import get_index
from rag.verify import THRESHOLD, verify

PAIRS = ROOT / "data" / "eval" / "verify_pairs.csv"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return round(p, 2), round(r, 2)


if __name__ == "__main__":
    ix = get_index("Constitution of India")
    arts = list(dict.fromkeys(c["article"] for c in ix.chunks if c.get("article")))
    verify("Warm up the model.", ix.chunks[:1])
    rows, t = list(csv.DictReader(open(PAIRS, encoding="utf-8"))), time.perf_counter()
    got = []
    for r in rows:
        nxt = arts[arts.index(r["article"]) + 1]
        chunks = [c for c in ix.chunks if c.get("article") in (r["article"], nxt)]
        v = verify(r["sentence"], chunks)[0]
        got.append((r["label"] == "supported", v["supported"], v["score"], r["sentence"]))
    ms = (time.perf_counter() - t) * 1000 / len(rows)
    tp = sum(g and p for g, p, *_ in got); fp = sum(p and not g for g, p, *_ in got); fn = sum(g and not p for g, p, *_ in got)
    tn = len(got) - tp - fp - fn
    sup, uns = prf(tp, fp, fn), prf(tn, fn, fp)
    res = {"n": len(got), "threshold": THRESHOLD, "supported_precision": sup[0], "supported_recall": sup[1],
           "unsupported_precision": uns[0], "unsupported_recall": uns[1], "accuracy": round((tp + tn) / len(got), 2), "ms_per_sentence": round(ms, 1),
           "errors": [{"sentence": s, "gold_supported": g, "score": sc} for g, p, sc, s in got if g != p]}
    print(json.dumps({k: v for k, v in res.items() if k != "errors"}))
    for e in res["errors"]:
        print(f"  wrong: gold={'supported' if e['gold_supported'] else 'unsupported'} score={e['score']}  {e['sentence']}")
    if "--save" in sys.argv:
        (ROOT / "data" / "eval" / "verify_scores.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
