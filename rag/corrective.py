"""Corrective retrieval: grade what was retrieved with a local cross-encoder (no LLM); if it looks weak,
retry with another method and then a locally rewritten keyword query (at most 2 retries); if every try is weak, refuse.

corrective_search(...) -> (chunks, trace). chunks == [] means "refuse". trace = [{attempt, method, query, score, verdict}],
verdict "pass" | "weak" | "refuse" (the last weak attempt), for the UI.
"""
import re

from rag.articles import split_comparison, split_multi
from rag.index import index_text
from rag.search import search

GRADER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # same model as the optional reranker: already downloaded
THRESHOLD = -5.0  # calibrated on the dev split only (scripts/calibrate_corrective.py)
GRADE_TOP = 5  # only the chunks the answer will use are graded
STOP = set("""a an the of to in on for and or is are was were be been do does did can could shall should will would may might must
what which who whom whose when where why how about say says said tell me please this that these those it its by with as at from
into under any there their his her he she they them i you we our your""".split())
_model = None


def _score(pairs) -> list[float]:
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(GRADER)
    return [float(s) for s in _model.predict(pairs)]


def grade(query: str, chunks: list[dict], scorer=None) -> float:
    """How well the chunks answer the query: best cross-encoder score; for a comparison or multi-part question,
    the weakest part's best score (every part must be covered). -inf when nothing was retrieved."""
    if not chunks:
        return float("-inf")
    scorer = scorer or _score
    parts = [p for p in (split_comparison(query) or split_multi(query) or [query]) if p != query] or [query]
    texts = [index_text(c)[:1000] for c in chunks[:GRADE_TOP]]
    scores = scorer([(p, t) for p in parts for t in texts])
    return min(max(scores[i * len(texts):(i + 1) * len(texts)]) for i in range(len(parts)))


def keywords(query: str) -> str:
    """Local query rewrite: drop question and filler words, keep the content words (and article numbers)."""
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", query) if w.lower() not in STOP]
    return " ".join(words) or query


ALT = {"bm25": "hybrid", "vector": "hybrid", "hybrid": "vector", "compare": "hybrid"}


def corrective_search(ix, query: str, method: str, k: int = 5, threshold: float = THRESHOLD, rerank: bool = False,
                      scorer=None, retries: int = 2) -> tuple[list[dict], list[dict]]:
    if method == "none":
        return [], []
    plan = [(method, query), (ALT.get(method, "hybrid"), query), ("hybrid" if method != "hybrid" else "bm25", keywords(query))]
    trace, seen = [], set()
    for m, q in plan[:retries + 1]:
        if (m, q) in seen:
            continue
        seen.add((m, q))
        chunks = search(ix, q, m, k, rerank=rerank)
        s = grade(query, chunks, scorer)  # always graded against the user's question, not the rewrite
        ok = s >= threshold
        trace.append({"attempt": len(trace) + 1, "method": m, "query": q, "score": round(s, 3) if chunks else None,
                      "verdict": "pass" if ok else "weak"})
        if ok:
            return chunks, trace
        if not chunks and m == method and q == query and re.search(r"\barticle\s*\d", query, re.I):
            break  # the named article does not exist: retrying cannot help
    trace[-1]["verdict"] = "refuse"
    return [], trace
