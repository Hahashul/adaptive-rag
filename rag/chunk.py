"""Stage 2a: page rows -> chunks. Per file, automatically: numbered Articles (Constitution-style), else headings and
numbered clauses (structure.py), else 200-word windows with 40-word overlap that never cross a page."""
from itertools import groupby

from rag.articles import split_articles, windows
from rag.structure import split_structured


def chunk(rows: list[dict]) -> list[dict]:
    out = []
    for _, group in groupby(rows, key=lambda r: r["file"]):
        group = list(group)
        arts = split_articles(group)
        if sum(1 for c in arts if c["article"]) >= 20:  # looks like a numbered-articles document
            found = arts
        elif structured := split_structured(group):
            found = structured
        else:
            found = [{"file": r["file"], "page": r["page"], "text": w} for r in group for w in windows(r["text"])]
        out += [{"id": len(out) + i, **c} for i, c in enumerate(found)]
    return out
