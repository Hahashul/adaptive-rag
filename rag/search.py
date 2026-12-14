"""Stage 3: vector, BM25, hybrid (reciprocal rank fusion) and compare search over an Index.

Every method returns chunks (copies) with a `score`. BM25 knows article numbers: a question naming
"Article 21" puts Article 21 first. rerank=True re-orders the top candidates with a cross-encoder.
"""
import numpy as np

from rag.articles import article_refs, split_comparison, split_multi  # noqa: F401  (re-exported)
from rag.index import Index, embed, index_text, tokens

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge query convention
RRF_K = 60
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cross = None


def _vector(ix: Index, q: str) -> list[tuple[int, float]]:
    scores, ids = ix.faiss.search(embed([QUERY_PREFIX + q]), len(ix.chunks))
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def _bm25(ix: Index, q: str) -> list[tuple[int, float]]:
    scores = ix.bm25.get_scores(tokens(q))
    refs = article_refs(q)
    if refs:  # the article the user named outranks chunks that merely mention it
        boost = float(scores.max()) + 1
        scores = scores + np.array([boost if c.get("article") in refs else 0 for c in ix.chunks])
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")]


def _hybrid(ix: Index, q: str) -> list[tuple[int, float]]:
    score: dict[int, float] = {}
    for ranking in (_vector(ix, q), [r for r in _bm25(ix, q) if r[1] > 0]):  # zero-score BM25 rows are noise
        for rank, (i, _) in enumerate(ranking, 1):
            score[i] = score.get(i, 0) + 1 / (RRF_K + rank)
    refs = article_refs(q)  # an article the user named comes first
    return sorted(score.items(), key=lambda kv: (ix.chunks[kv[0]].get("article") not in refs, -kv[1]))


def _compare(ix: Index, q: str) -> list[tuple[int, float]]:
    """Run each part of a comparison on its own, then take turns so every part gets results."""
    lists = [_bm25(ix, p) if article_refs(p) else _hybrid(ix, p) for p in split_comparison(q) or split_multi(q) or [q]]
    if len(lists) > 2 and not article_refs(q):  # concept comparison: the whole question gets two slots per round
        lists.insert(1, lists[0][1:])
    out, seen = [], set()
    for row in (r for rows in zip(*lists) for r in rows):
        if row[0] not in seen:
            seen.add(row[0])
            out.append(row)
    return out


METHODS = {"vector": _vector, "bm25": _bm25, "hybrid": _hybrid, "compare": _compare, "none": lambda ix, q: []}


def _rerank(ix: Index, q: str, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
    global _cross
    from sentence_transformers import CrossEncoder

    _cross = _cross or CrossEncoder(RERANK_MODEL)
    scores = _cross.predict([(q, index_text(ix.chunks[i])) for i, _ in ranked])
    return sorted(((i, float(s)) for (i, _), s in zip(ranked, scores)), key=lambda r: -r[1])


def search(ix: Index, query: str, method: str = "hybrid", k: int = 5, rerank: bool = False, pool: int = 20) -> list[dict]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    refs = article_refs(query)
    if refs and any(c.get("article") for c in ix.chunks) and not any(c.get("article") in refs for c in ix.chunks):
        return []  # the question names an article the document does not have
    ranked = METHODS[method](ix, query)
    if rerank:
        ranked = _rerank(ix, query, ranked[:pool])
    return [{**ix.chunks[i], "score": s} for i, s in ranked[:k]]
