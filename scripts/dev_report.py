"""Developer helper: dev-set table plus per-question misses/fixes. Usage: python scripts/dev_report.py [dev|test]"""
import sys

from rag.chunk import chunk
from rag.evaluate import ROOT, evaluate, load_questions, table
from rag.extract import extract_dir
from rag.index import build
from rag.router import Router

ix = build(chunk(extract_dir(ROOT / "data" / "constitution")))
res = evaluate(ix, load_questions(sys.argv[1] if len(sys.argv) > 1 else "dev"), Router())
print(table(res))
for q in res["per_question"]:
    bad = []
    if q["corrected_query"]:
        bad.append("FIX " + q["corrected_query"])
    if q["hit"] is False:
        bad.append(f"MISS {q['ranks']}")
    if bad:
        print(q["question"][:55], "|", " ; ".join(bad))
