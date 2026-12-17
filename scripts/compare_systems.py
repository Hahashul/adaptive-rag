"""Same questions through (a) the LLM alone, (b) basic vector RAG, (c) our adaptive pipeline.
Counts per system: correct answers, wrong answers, made-up citations, correct refusals, false refusals.

Resumable: each finished (system, question) is a line in data/eval/harness/<split>.jsonl and is skipped next time.
Cached: every Gemini reply is stored in data/eval/harness/llm_cache.json, so a rerun costs nothing.
Safe by default: without --yes it only prints the call estimate. --mock uses a fake LLM (no network).

Run: PYTHONPATH=. python scripts/compare_systems.py [--split dev] [--limit N] [--yes | --mock]
"""
import json
import re
import sys
from pathlib import Path

from rag.answer import _refused, answer
from rag.evaluate import ROOT, load_questions
from rag.pipeline import ask_question
from rag.router import Router
from rag.search import search

OUT = ROOT / "data" / "eval" / "harness"
SYSTEMS = ("llm_only", "vector_rag", "ours")
NO_RAG = ("Answer this question about the Constitution of India in 2-4 plain sentences. After every claim cite the source as "
          "[Article N, p.P] (P = page of the official 2022 pocket edition). If the Constitution does not answer it, reply exactly NOT_FOUND.\n\n"
          "Question: {q}\nAnswer:")
CITE = re.compile(r"\[([^\]]*)\]")


def ask(system: str, q: str, ix, llm) -> dict:
    if system == "llm_only":
        reply = llm(NO_RAG.format(q=q)).strip()
        return {"answer": reply, "found": not _refused(reply)}
    if system == "vector_rag":
        r = answer(q, search(ix, q, "vector", 5), llm)
    else:
        r = ask_question(ix, q, Router(), llm, check=False)
    return {"answer": r["answer"], "found": r["found"]}


def _pages(ix) -> dict:
    """article -> set of PDF pages its text spans (a chunk can run onto the next page)."""
    out: dict = {}
    for c in ix.chunks:
        if c.get("article"):
            out.setdefault(c["article"].upper(), set()).update({c["page"], c["page"] + 1})
    return out


def judge(row: dict, res: dict, pages: dict) -> dict:
    """Citations in the reply are checked against the real document: an Article that does not exist, or a page
    that article is not on, is made up. Correct = answered and cites an expected article (or the expected file+page)."""
    cites = CITE.findall(res["answer"]) if res["found"] else []
    arts, made_up = [], 0
    for c in cites:
        a = re.search(r"Article\s+(\d{1,3}[A-Z]{0,2})", c, re.I)
        p = re.search(r"p\.\s*(\d+)", c)
        if a:
            arts.append(a.group(1).upper())
            made_up += a.group(1).upper() not in pages or bool(p and int(p.group(1)) not in pages[a.group(1).upper()])
    hit = bool(row["articles"]) and any(a in [x.upper() for x in row["articles"]] for a in arts) or bool(
        row["file"] and any(f"p.{row['page']}" in c and row["file"] in c for c in cites))
    answerable = row["expect_found"]
    return {"correct": answerable and res["found"] and hit, "wrong": res["found"] and not (answerable and hit),
            "made_up_citations": made_up, "citations": len(cites),
            "correct_refusal": not answerable and not res["found"], "false_refusal": answerable and not res["found"]}


def estimate(rows, done, ix) -> int:
    """Upper bound of new LLM calls: one per (system, question) not done yet; vector RAG skips empty retrievals."""
    n = 0
    for r in rows:
        for s in SYSTEMS:
            if (s, r["question"]) not in done:
                n += s != "vector_rag" or bool(search(ix, r["question"], "vector", 5))
    return n


def load_done(path: Path) -> dict:
    if not path.exists():
        return {}
    return {(d["system"], d["question"]): d for d in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if d}


def run(rows, ix, llm, path: Path, systems=SYSTEMS) -> list[dict]:
    """Ask every remaining (system, question), appending each result as soon as it is done (so a crash loses nothing)."""
    done, pages = load_done(path), _pages(ix)
    path.parent.mkdir(parents=True, exist_ok=True)
    for r in rows:
        for s in systems:
            if (s, r["question"]) in done:
                continue
            try:
                res = ask(s, r["question"], ix, llm)
            except Exception as e:  # model busy / quota: stop here, rerun later resumes
                print(f"stopped at {s} / {r['question']!r}: {type(e).__name__}: {e}")
                return list(done.values())
            d = {"system": s, "question": r["question"], "type": r.get("type"), **res, **judge(r, res, pages)}
            done[(s, r["question"])] = d
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(d) + "\n")
    return list(done.values())


def summary(results: list[dict]) -> dict:
    out = {}
    for s in SYSTEMS:
        rs = [d for d in results if d["system"] == s]
        if rs:
            out[s] = {"n": len(rs), **{k: sum(int(d[k]) for d in rs) for k in ("correct", "wrong", "made_up_citations", "citations", "correct_refusal", "false_refusal")}}
    return out


if __name__ == "__main__":
    from rag.library import get_index
    from rag.llm import cached, call

    argv = sys.argv[1:]
    split = argv[argv.index("--split") + 1] if "--split" in argv else "dev"
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
    rows = [r for r in load_questions(split) if r.get("type") != "chitchat"][:limit]
    ix = get_index("Constitution of India")
    path = OUT / (f"{split}.mock.jsonl" if "--mock" in argv else f"{split}.jsonl")
    n = estimate(rows, load_done(path), ix)
    print(f"{len(rows)} questions x {len(SYSTEMS)} systems: up to {n} Gemini calls (replies already cached cost 0)")
    if "--mock" in argv:
        llm = lambda p: "NOT_FOUND"  # noqa: E731
    elif "--yes" in argv:
        llm = cached(call, OUT / "llm_cache.json")
    else:
        sys.exit("Dry run: add --yes to make the calls, or --mock to test without the network.")
    res = summary(run(rows, ix, llm, path))
    print(f"{'system':<11}{'n':>4}{'correct':>9}{'wrong':>7}{'made-up cites':>15}{'correct refusals':>18}{'false refusals':>16}")
    for s, v in res.items():
        print(f"{s:<11}{v['n']:>4}{v['correct']:>9}{v['wrong']:>7}{v['made_up_citations']:>9}/{v['citations']:<5}{v['correct_refusal']:>18}{v['false_refusal']:>16}")
    (OUT / f"{split}{'.mock' if '--mock' in argv else ''}.summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
