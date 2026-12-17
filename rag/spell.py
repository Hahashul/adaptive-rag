"""Fix misspelt query words against the words the documents really contain (difflib, no extra package)."""
import difflib
import re
from collections import Counter
from functools import cache

from rag.index import MODEL, Index, tokens
from rag.router import CHITCHAT


@cache
def _english() -> frozenset:
    """Whole words the embedding model's tokenizer knows ("privacy", not "maraagie"): a free dictionary, already downloaded."""
    from transformers import AutoTokenizer

    return frozenset(AutoTokenizer.from_pretrained(MODEL).get_vocab())


def _vocab(ix: Index) -> Counter:
    if not hasattr(ix, "vocab"):
        ix.vocab = Counter(w for c in ix.chunks for w in tokens(c["text"]) if w.isalpha() and len(w) >= 4)
    return ix.vocab


def correct_query(ix: Index, query: str, cutoff: float = 0.75) -> str:
    """Replace unknown lowercase words (4+ letters) with the closest corpus word; numbers and capitalised
    proper nouns (except a sentence's first word) stay as typed. Ties go to the more common word."""
    if CHITCHAT.match(query) and len(query.split()) <= 6:
        return query  # "Thanks, that helps" is small talk, not a misspelling
    vocab = _vocab(ix)
    first = True

    def fix(m):
        nonlocal first
        w, was_first, first = m.group(0), first, False
        if len(w) < 4 or w.lower() in vocab or (w[0].isupper() and not was_first) or w.isupper():
            return w
        lw = w.lower()
        if lw in _english():
            return w  # a real word the documents just don't use: "internet" must not become "interest"
        stems = [lw[:-n] for suffix, n in (("s", 1), ("es", 2), ("ed", 2), ("ed", 1), ("ing", 3)) if lw.endswith(suffix)]
        if any(v in vocab for v in stems):
            return w  # a plain inflection of a corpus word ("appoints", "audits") is not a typo
        near = [v for v in difflib.get_close_matches(lw, vocab, 5, cutoff) if v[0] == lw[0]]  # typos rarely change the first letter
        if not near:
            return w
        best = max(near, key=lambda v: (round(difflib.SequenceMatcher(None, lw, v).ratio(), 2), vocab[v]))
        if lw.endswith("s") and not best.endswith("s"):
            best += "s"  # "apoints" -> "appoints", not "appoint"
        return best.capitalize() if w[0].isupper() else best

    return re.sub(r"[A-Za-z]+", fix, query)
