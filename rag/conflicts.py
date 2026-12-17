"""Contradiction detector: do the top retrieved passages disagree with each other? Local models only, no LLM.

find_conflicts(chunks) -> [{"reason", "score", "a": side, "b": side}], side = {"file", "page", "id", "label", "span": {start, end, text}}
(span = exact character range in that chunk's "text"). Two sentences from different chunks are compared only when they are
on the same topic (embedding similarity + a shared content word). Numbers decide when both carry comparable ones
(same unit, different values: "75 percent" vs "65 percent"); otherwise the NLI model's contradiction probability does.
"""
import math
import re
from itertools import combinations

import numpy as np

from rag.index import embed

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
TOPIC_SIM = 0.75  # sentence vs sentence: set before testing
QUESTION_SIM = 0.65  # sentence vs question: picked on the "calib" demo questions; "heldout" ones were written before checking
CONTRA = 0.7
TOP = 5
_SENT = re.compile(r"[^.!?]+(?:[.!?]+|$)")
_NUM = re.compile(r"(?:(rs\.?|inr|₹|\$)\s*(\d[\d,]*(?:\.\d+)?))|(\d[\d,]*(?:\.\d+)?)\s*(%|percent|per cent|am|pm|days?|weeks?|months?|years?|hours?|minutes?|marks?|credits?)\b", re.I)
_WORD = re.compile(r"[a-z]+")
_BARE = re.compile(r"\b\d+\b")
STOP = set("""a an the of to in on for and or is are was were be been do does can could shall should will would may might must
at by with as from into if they their it its this that these those every each all any not no only than then there per least most
need needs students student""".split())
UNIT = {"%": "percent", "per cent": "percent", "day": "days", "week": "weeks", "month": "months", "year": "years", "hour": "hours",
        "minute": "minutes", "mark": "marks", "credit": "credits", "am": "time", "pm": "time", "rs": "money", "rs.": "money", "inr": "money",
        "₹": "money", "$": "money"}
_nli = None


def _contradiction(pairs) -> list[float]:
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder

        _nli = CrossEncoder(NLI_MODEL)
    idx = {v.lower(): k for k, v in _nli.config.id2label.items()}["contradiction"]
    out = []
    for row in _nli.predict(pairs):
        z = [math.exp(x - max(row)) for x in row]
        out.append(z[idx] / sum(z))
    return out


def numbers(s: str) -> dict:
    """{unit: {values}}: 'at least 75 percent' -> {'percent': {75.0}}; '10 pm' -> {'time': {22.0}}; 'Rs 1000' -> {'money': {1000.0}}."""
    out: dict = {}
    for m in _NUM.finditer(s):
        if m.group(1):
            unit, val = "money", float(m.group(2).replace(",", ""))
        else:
            raw = m.group(4).lower()
            unit, val = UNIT.get(raw, raw), float(m.group(3).replace(",", ""))
            if raw == "pm" and val < 12:
                val += 12
        out.setdefault(unit, set()).add(val)
    return out


def _words(s: str) -> set:
    return {w.rstrip("s") for w in _WORD.findall(s.lower()) if w not in STOP and len(w) > 2 and w not in UNIT}


def _sentences(chunks):
    for c in chunks:
        for m in _SENT.finditer(c["text"]):
            text = m.group().strip()
            if len(text.split()) >= 4:
                start = m.start() + len(m.group()) - len(m.group().lstrip())
                yield c, start, start + len(text), text


def _side(c, s, e):
    return {"file": c["file"], "page": c["page"], "id": c.get("id"), "label": c.get("label"), "span": {"start": s, "end": e, "text": c["text"][s:e]}}


def find_conflicts(chunks: list[dict], question: str | None = None, contradiction=None, sim=None) -> list[dict]:
    """`question` given: only sentences about the question are compared (a real but off-topic conflict is not raised)."""
    contradiction = contradiction or _contradiction
    sents = list(_sentences(chunks[:TOP]))
    if question and len(sents) >= 2:
        from rag.search import QUERY_PREFIX

        rel = embed([QUERY_PREFIX + question]) @ embed([t for *_, t in sents]).T
        sents = [x for x, r in zip(sents, rel[0]) if r >= QUESTION_SIM]
    if len(sents) < 2:
        return []
    vecs = sim(sents) if sim else embed([t for *_, t in sents])
    cos = np.asarray(vecs) @ np.asarray(vecs).T
    cands, out = [], []
    for i, j in combinations(range(len(sents)), 2):
        (ci, si, ei, ti), (cj, sj, ej, tj) = sents[i], sents[j]
        if ci is cj or cos[i, j] < TOPIC_SIM or not (_words(ti) & _words(tj)):
            continue  # same passage, or not about the same thing
        ni, nj = numbers(ti), numbers(tj)
        shared = [u for u in ni if u in nj]
        if _BARE.search(ti) and _BARE.search(tj) and not shared:
            continue  # numbers without a unit (years, editions, clause numbers): not a limit, and NLI misreads them
        if shared:  # numbers decide; NLI is unreliable on them
            diff = [u for u in shared if ni[u] != nj[u]]
            if diff:
                u = diff[0]
                out.append({"reason": f"different {u}: {_fmt(ni[u], u)} vs {_fmt(nj[u], u)}", "score": round(float(cos[i, j]), 3),
                            "a": _side(ci, si, ei), "b": _side(cj, sj, ej)})
            continue
        cands.append((i, j))
    if cands:
        both = contradiction([(sents[i][3], sents[j][3]) for i, j in cands] + [(sents[j][3], sents[i][3]) for i, j in cands])
        for k, (i, j) in enumerate(cands):
            p = max(both[k], both[k + len(cands)])
            if p >= CONTRA:
                out.append({"reason": f"statements contradict (NLI {p:.2f})", "score": round(p, 3),
                            "a": _side(*sents[i][:3]), "b": _side(*sents[j][:3])})
    seen, uniq = set(), []
    for c in sorted(out, key=lambda c: -c["score"]):  # one conflict per pair of passages
        key = frozenset((c["a"]["file"], c["a"]["id"], c["b"]["file"], c["b"]["id"]))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def _fmt(vals, unit):
    if unit == "time":
        return ", ".join(f"{int(v) % 12 or 12} {'pm' if v >= 12 else 'am'}" for v in sorted(vals))
    return ", ".join(f"{v:g}" for v in sorted(vals)) + ("" if unit == "money" else f" {unit}")
