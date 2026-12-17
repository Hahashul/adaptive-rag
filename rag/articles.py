"""Article-aware chunking for the Constitution of India PDF (official Legislative Department layout).

One chunk per Article, with Part, title and start page; long articles split into word windows.
Preamble, Schedules and Appendices become word-window chunks labelled by section.
"""
import re

SIZE, OVERLAP = 200, 40
DASH = "[\u2014\u2013\ufffd]"
ORD = "FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH"
HEAD = re.compile(
    r"^[ \t]*(?:\d+[^\w\s]{0,2}\[[ \t]*)?(\d{1,3}[A-Z]{0,2})\.[ \t]+(?=[A-Z\[]|\d+[^\w\s]{0,2}\[)"
    rf"(?P<title>[^\n]*?(?:\n[^\n]*?){{0,3}}?)\.?[ \t]*(?:\n[ \t]*)?{DASH}", re.M)
PART = re.compile(r"^[ \t]*(?:\d+[^\w\s]{0,2}\[[ \t]*)?PART[ \t]+([IVXL]+[A-Z]*)[ \t]*$", re.M)  # "1[PART IVA" when inserted by amendment
SCHEDULE = re.compile(rf"^[ \t]*(?:\d+[^\w\s]{{0,2}}\[)?[ \t]*({ORD})[ \t]+SCHEDULE\b", re.M)
PREAMBLE = re.compile(r"^[ \t]*PREAMBLE[ \t]*$", re.M)
APPENDIX = re.compile(r"^[ \t]*APPENDIX[ \t]+([IVX]+)[ \t]*$", re.M)
HEADER_PART = re.compile(r"\(Part\s+([IVXL]+[A-Z]*)\.")
HEADER_SECTION = re.compile(r"\((\w+ Schedule|Appendix [IVX]+)\)")
FOOTNOTE = re.compile(
    r"^[ \t]*(?:_{5,}[ \t]*$|\d{1,2}\.?[ \t]+(?:Subs|Ins|Added|Omitted|Rep|Re-?numbered|The words|The figure|Entry|Entries|Cl\.|Art\.|Sub-cl)\b)", re.M)


def windows(text: str) -> list[str]:
    w = text.split()
    out = []
    for start in range(0, max(len(w), 1), SIZE - OVERLAP):
        if not w or (start > 0 and start + OVERLAP >= len(w)):
            break
        out.append(" ".join(w[start:start + SIZE]))
    return out


def clean(text: str) -> tuple[str, str | None, str | None]:
    """-> (text without running header/page number/footnotes, Part from header, Schedule/Appendix from header)"""
    lines = text.split("\n")
    head = "\n".join(lines[:4])
    part = (HEADER_PART.search(head) or [None, None])[1]
    section = (HEADER_SECTION.search(head) or [None, None])[1]
    body = [l for k, l in enumerate(lines) if k >= 4 or not (
        re.match(r"\s*THE CONSTITUTION OF\s+INDIA", l) or re.match(r"\s*\(.*\)\s*$", l) or re.fullmatch(r"\s*\d{1,3}\s*", l))]
    out = "\n".join(body)
    cut = FOOTNOTE.search(out)
    return (out[:cut.start()] if cut else out), part, section


def _key(num: str):
    n = re.match(r"\d+", num).group()
    return int(n), num[len(n):]


def split_articles(rows: list[dict], start_page: int = 1) -> list[dict]:
    out, cur, part, section, last = [], None, None, None, None
    file = rows[0]["file"] if rows else ""

    def close():
        nonlocal cur
        if cur and not cur["text"].lstrip().startswith("Omitted"):
            text = " ".join(cur["text"].split())
            for i, w in enumerate(windows(text)):
                out.append({**cur, "text": w})
        cur = None

    for r in rows:
        if r["page"] < start_page:
            continue
        text, hpart, hsection = clean(r["text"])
        if re.match(r"\s*(?:Contents|PREFACE)\b", text):
            continue  # table of contents / preface pages would give false headings
        if hsection and hsection != section:
            close()
            section = hsection
        elif hpart and not hsection:
            section, part = None, hpart
        events = []  # (pos, end, kind, value)
        events += [(m.start(), m.end(), "sched", m.group(1).title() + " Schedule") for m in SCHEDULE.finditer(text)]
        events += [(m.start(), m.end(), "sched", "Appendix " + m.group(1)) for m in APPENDIX.finditer(text)]
        if section is None:
            events += [(m.start(), m.end(), "part", m.group(1)) for m in PART.finditer(text)]
            events += [(m.start(), m.end(), "head", m) for m in HEAD.finditer(text)]
            events += [(m.start(), m.end(), "pre", "Preamble") for m in PREAMBLE.finditer(text)]
        events.sort(key=lambda e: e[0])
        pos, buf = 0, ""  # buf collects section text of this page
        accepted = []
        for e in events:
            if e[2] == "head":
                k = _key(e[3].group(1))
                if last and not (last < k and k[0] - last[0] <= 25):
                    continue  # footnote or other false heading
                last = k
            accepted.append(e)

        def add(seg):
            nonlocal buf
            if cur is not None:
                cur["text"] += " " + seg
            elif section is not None:
                buf += " " + seg

        for pos_e, end, kind, val in accepted:
            add(text[pos:pos_e])
            pos = pos_e
            if kind == "part":
                close()
                part, pos = val, end
            elif kind in ("sched", "pre"):
                close()
                section = val
            else:
                close()
                title = " ".join(re.sub(r"\d+[^\w\s]{0,2}\[|[\[\]]", " ", val.group("title")).split()).rstrip(". ")
                cur = {"file": file, "page": r["page"], "article": val.group(1), "title": title, "part": part, "section": None, "text": ""}
                pos = end
        add(text[pos:])
        if section is not None and buf.strip():
            for w in windows(" ".join(buf.split())):
                out.append({"file": file, "page": r["page"], "article": None, "title": None, "part": None, "section": section, "text": w})
        if section == "Preamble":
            section = None  # the preamble is one page; articles follow
    close()
    return out


def citation(c: dict) -> str:
    """'Article 21, Part III, p.45' for article chunks, 'Sixth Schedule, p.300' for sections, '<file>, Section 4.2, p.7' for other documents' headings, 'file p.N' otherwise."""
    if c.get("article"):
        return f"Article {c['article']}" + (f", Part {c['part']}" if c.get("part") else "") + f", p.{c['page']}"
    if c.get("section"):
        return f"{c['section']}, p.{c['page']}"
    if c.get("label"):
        return f"{c['file']}, {c['label']}, p.{c['page']}"
    return f"{c['file']} p.{c['page']}"


_N = r"\d{1,4}[A-Za-z]{0,2}"  # 4 digits, so "Article 9999" is not read as Article 999
REF = re.compile(rf"\bart(?:icles?|s?\.)?\s*({_N}(?:\s*(?:,|and|&|vs\.?|versus|or|to|with)\s*(?:art(?:icles?|\.)?\s*)?{_N}\b)*)", re.I)
CUE = re.compile(r"\b(vs\.?|versus|compare[ds]?|comparison|differences?|differ)\b", re.I)


def article_refs(question: str) -> list[str]:
    """Article numbers named in a question: 'Art 19 vs 21' -> ['19', '21']."""
    nums = [n.upper() for m in REF.finditer(question) for n in re.findall(_N, m.group(1))]
    return list(dict.fromkeys(nums))


def split_comparison(question: str) -> list[str] | None:
    """Sub-queries for a comparison question, or None. Articles -> one query each; concepts -> [question, A, B]."""
    if not CUE.search(question):
        return None
    refs = article_refs(question)
    if len(refs) >= 2:
        return [f"Article {n}" for n in refs]
    body = re.sub(r"(?i)^(what\s+(is|are)\s+the\s+)?(differences?|comparison)\s+between\s+|^compare\s+|[?.\s]+$", "", question.strip())
    parts = [p.strip() for p in re.split(r"(?i)\s+(?:vs\.?|versus|and|with|from)\s+", body) if p.strip()]
    return [question] + parts if len(parts) >= 2 else None


def split_multi(question: str) -> list[str] | None:
    """Sub-questions of a multi-part question ("A? B?" or "A and what is B?"), or None."""
    qs = [q.strip() for q in re.split(r"(?<=\?)\s+", question.strip()) if q.strip()]
    if len(qs) < 2:
        qs = re.split(r"(?i),?\s+and\s+(?=(?:what|who|how|which|when|where|why|can|does|is|are)\b)", question.strip().rstrip("?"))
    qs = [q.strip() for q in qs]
    return qs if len(qs) >= 2 and all(len(q.split()) >= 3 for q in qs) else None
