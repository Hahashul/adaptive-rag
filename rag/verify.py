"""Sentence verification: is each answer sentence backed by a retrieved chunk? Local NLI model, no LLM.

verify(answer, chunks) -> [{"sentence", "supported", "score", "source": {file, page, article, part, section, id} | None,
"span": {"start", "end", "text"} | None}]. `span` is the exact character range inside source chunk["text"] to highlight.
score = entailment probability of the best 1-2 sentence window of any chunk.
"""
import math
import re

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
THRESHOLD = 0.5  # fixed in advance (not tuned on the labelled set)
TOP = 6  # windows per sentence sent to the model, picked by word overlap
_model = None
_SENT = re.compile(r"[^.!?;]+(?:[.!?;]+|$)")
_CITE = re.compile(r"\s*\[[^\]]*\]")
_WORD = re.compile(r"[a-z0-9]+")


def _entail(pairs) -> list[float]:
    """Entailment probabilities for (premise, hypothesis) pairs."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(NLI_MODEL)
    labels = {v.lower(): k for k, v in _model.config.id2label.items()}
    out = []
    for row in _model.predict(pairs):
        z = [math.exp(x - max(row)) for x in row]
        out.append(z[labels["entailment"]] / sum(z))
    return out


def sentences(text: str) -> list[str]:
    """Answer sentences without their [citations]; empty and citation-only pieces dropped."""
    out = []
    for m in re.finditer(r"(?:\[[^\]]*\]|\.(?=\d)|[^.!?\[])+(?:[.!?]+|$)", text):
        s = _CITE.sub("", m.group()).strip()
        if len(_WORD.findall(s.lower())) >= 3:
            out.append(s)
    return out


def windows(text: str) -> list[tuple[int, int]]:
    """(start, end) of every sentence and every pair of neighbouring sentences in a chunk."""
    spans = [(m.start(), m.end()) for m in _SENT.finditer(text) if m.group().strip()]
    spans = [(s + len(text[s:e]) - len(text[s:e].lstrip()), e) for s, e in spans]
    return spans + [(a[0], b[1]) for a, b in zip(spans, spans[1:])]


def verify(answer: str, chunks: list[dict], entail=None, threshold: float = THRESHOLD) -> list[dict]:
    entail = entail or _entail
    cands = [(c, s, e) for c in chunks for s, e in windows(c["text"])]
    out = []
    for sent in sentences(answer):
        words = set(_WORD.findall(sent.lower()))
        best = sorted(cands, key=lambda x: -len(words & set(_WORD.findall(x[0]["text"][x[1]:x[2]].lower()))))[:TOP]
        if not best:
            out.append({"sentence": sent, "supported": False, "score": 0.0, "source": None, "span": None})
            continue
        scores = entail([(c["text"][s:e], sent) for c, s, e in best])
        i = max(range(len(best)), key=scores.__getitem__)
        c, s, e = best[i]
        out.append({"sentence": sent, "supported": scores[i] >= threshold, "score": round(scores[i], 3),
                    "source": {k: c.get(k) for k in ("id", "file", "page", "article", "part", "section")},
                    "span": {"start": s, "end": e, "text": c["text"][s:e]}})
    return out
