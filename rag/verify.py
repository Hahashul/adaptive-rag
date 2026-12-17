"""Sentence verification: is each answer sentence backed by a retrieved chunk? Local NLI model, no LLM.

verify(answer, chunks) -> [{"sentence", "supported", "score", "source": {file, page, article, part, section, id} | None,
"span": {"start", "end", "text"} | None}]. `span` is the exact character range inside source chunk["text"] to highlight.
score = entailment probability of the best 1-2 sentence window of any chunk.
"""
import math
import re

from rag.answer import cited_in
from rag.articles import citation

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


def _split(text: str) -> list[list[str]]:
    """[[sentence without citations, its citations], ...]. Short pieces ("No.") join the next sentence, so none is lost."""
    out, short, cites = [], "", ""
    for m in re.finditer(r"(?:\[[^\]]*\]|\.(?=\d)|[^.!?\[])+(?:[.!?]+|$)", text):
        piece = m.group()
        lead = re.match(r"(?:\s*\[[^\]]*\])*", piece).group()  # "A is true. [c]": [c] belongs to the sentence before
        if out and not short:
            out[-1][1] += lead
        else:
            cites += lead
        piece = piece[len(lead):]
        cites += "".join(re.findall(r"\[[^\]]*\]", piece))
        short = f"{short} {_CITE.sub('', piece).strip()}".strip()
        if len(_WORD.findall(short.lower())) >= 3:
            out.append([short, cites])
            short, cites = "", ""
    if _WORD.search(short.lower()):  # a short tail joins the last sentence; a short whole answer ("Rs 5000") stands alone
        if out:
            out[-1] = [f"{out[-1][0]} {short}", out[-1][1] + cites]
        else:
            out.append([short, cites])
    return out


def sentences(text: str) -> list[str]:
    """Answer sentences without their [citations]."""
    return [s for s, _ in _split(text)]


def _literal(sent: str, text: str) -> bool:
    """A short answer with a number ("Rs 5000") is supported when the passage says exactly that; NLI is unreliable on fragments."""
    norm = lambda s: " " + " ".join(_WORD.findall(re.sub(r"(?<=\d),(?=\d)", "", s.lower()))) + " "
    return len(sent.split()) <= 3 and bool(re.search(r"\d", sent)) and norm(sent) in norm(text)


_SOURCE = r"(?:(?:article|section|clause|rule)\s+[\w.()]+|(?:the|this)\s+(?:[\w-]+\s+){0,3}?(?:constitution|document|rules?|rulebook|text|handbook|policy|guide))"
_LEADS = [(re.compile(p, re.I), r) for p, r in (
    (r"^(?:however|also|additionally|in addition|furthermore)\s*,\s*", ""),
    (r"^according to [^,]{1,80},\s*", ""),
    (rf"^{_SOURCE}\s+(?:states|says|provides|specifies|notes)(?:\s+that)?\s*[:,]?\s*", ""),
    (rf"^{_SOURCE}\s+requires?\s+(\w+)\s+to\s+", r"\1 must "),
    (r",?\s+according to [^,.]{1,80}(?=\W*$)", ""),
)]


def _unframed(sent: str) -> tuple[str, set[str]]:
    """(the claim without its introduction, numbers that introduction named). NLI scores "X" 0.99 and
    "Article 21 states that X" 0.001, so the claim is also tried alone, on passages that carry those numbers."""
    claim = sent
    for pattern, repl in _LEADS:
        claim = pattern.sub(repl, claim)
    nums = lambda s: {w for w in _WORD.findall(s.lower()) if any(ch.isdigit() for ch in w)}
    return claim.strip(' "\u201c\u201d'), nums(sent) - nums(claim)


def windows(text: str) -> list[tuple[int, int]]:
    """(start, end) of every sentence and every pair of neighbouring sentences in a chunk."""
    spans = [(m.start(), m.end()) for m in _SENT.finditer(text) if m.group().strip()]
    spans = [(s + len(text[s:e]) - len(text[s:e].lstrip()), e) for s, e in spans]
    return spans + [(a[0], b[1]) for a, b in zip(spans, spans[1:])]


def verify(answer: str, chunks: list[dict], entail=None, threshold: float = THRESHOLD) -> list[dict]:
    entail = entail or _entail
    anywhere = cited_in(answer, chunks) or chunks
    out = []
    for sent, cites in _split(answer):
        # a sentence with a page citation is judged only on what it cites; without one, on the answer's cited chunks
        pool = cited_in(cites, chunks) if re.search(r"p\.\s*\d", cites) else anywhere
        cands = [(c, s, e) for c in pool for s, e in windows(c["text"])]
        words = set(_WORD.findall(sent.lower()))
        best = sorted(cands, key=lambda x: -len(words & set(_WORD.findall(x[0]["text"][x[1]:x[2]].lower()))))[:TOP]
        if not best:
            out.append({"sentence": sent, "supported": False, "score": 0.0, "source": None, "span": None})
            continue
        exact = [float(_literal(sent, c["text"][s:e])) for c, s, e in best]
        scores = exact if any(exact) else entail([(c["text"][s:e], sent) for c, s, e in best])
        claim, named = _unframed(sent)
        if claim != sent and not any(exact):
            ok = [j for j, (c, _, _) in enumerate(best) if named <= set(_WORD.findall(f"{citation(c)} {c['file']} {c['text']}".lower()))]
            for j, x in zip(ok, entail([(best[j][0]["text"][best[j][1]:best[j][2]], claim) for j in ok]) if ok else []):
                scores[j] = max(scores[j], x)
        i = max(range(len(best)), key=scores.__getitem__)
        c, s, e = best[i]
        out.append({"sentence": sent, "supported": scores[i] >= threshold, "score": round(scores[i], 3),
                    "source": {k: c.get(k) for k in ("id", "file", "page", "article", "part", "section", "collection")},
                    "span": {"start": s, "end": e, "text": c["text"][s:e]}})
    return out
