"""Generic structure-aware splitting for any document: headings, numbered clauses, "Section 5", "Chapter 3", markdown.

Each chunk keeps its heading as `label` ("Section 4.2"), `title` and the page it starts on, so a citation reads
"handbook.pdf, Section 4.2, p.7". Returns None when a file has fewer than 3 headings (caller falls back to windows).
"""
import re

from rag.articles import OVERLAP, SIZE

WORD = r"(?:Chapter|Section|Article|Part|Rule|Clause|Schedule|Appendix)"
NAMED = re.compile(rf"^(?P<label>{WORD}\s+(?:\d+(?:\.\d+)*[A-Za-z]?|[IVXLC]+))\b[\s.:)\-\u2013\u2014]*(?P<title>.*)$", re.I)
NUMBERED = re.compile(r"^(?P<num>\d+(?:\.\d+){0,3})[.)]?\s+(?P<title>[A-Z][^\n.]{2,80})$")
MARKDOWN = re.compile(r"^#{1,6}\s+(?P<title>.+?)\s*#*$")
MIN_HEADINGS = 3


def heading(line: str) -> tuple[str, str] | None:
    """(label, title) if the line is a heading."""
    line = line.strip()
    if m := MARKDOWN.match(line):
        return m["title"], m["title"]
    if m := NAMED.match(line):
        label = m["label"].split()
        return f"{label[0].capitalize()} {label[1].upper()}", m["title"].strip()
    if (m := NUMBERED.match(line)) and len(line.split()) <= 12:
        return f"Section {m['num']}", m["title"].strip()
    return None


def split_structured(rows: list[dict]) -> list[dict] | None:
    sections = []  # {label, title, page, words, pages, head} ; head = words in the heading line itself
    for r in rows:
        for line in r["text"].splitlines():
            if not line.strip() or line.strip().isdigit():  # blank lines and bare page numbers
                continue
            h = heading(line)
            if h or not sections:
                sections.append({"label": h[0] if h else None, "title": h[1] if h else None, "page": r["page"], "words": [], "pages": [], "head": len(line.split()) if h else 0})
            words = line.split()
            sections[-1]["words"] += words
            sections[-1]["pages"] += [r["page"]] * len(words)
    if sum(1 for s in sections if s["label"]) < MIN_HEADINGS:
        return None
    merged = []
    for s in sections:  # a heading with no text of its own ("Chapter 3" above "3.1 ...") joins the next section
        if merged and s["label"] and merged[-1]["label"] and len(merged[-1]["words"]) == merged[-1]["head"]:
            carry = merged.pop()
            s["words"], s["pages"], s["page"] = carry["words"] + s["words"], carry["pages"] + s["pages"], carry["page"]
        merged.append(s)
    out = []
    for s in merged:
        words = s["words"]
        for i in range(0, max(len(words), 1), SIZE - OVERLAP):
            part = words[i:i + SIZE]
            if not part or (i and len(part) <= OVERLAP):
                break
            out.append({"file": rows[0]["file"], "page": s["pages"][i], "label": s["label"], "title": s["title"], "text": " ".join(part)})
    return out
