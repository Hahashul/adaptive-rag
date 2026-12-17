"""Thin HTTP layer over the engine (rag/) for the React app in web/. Run: python -m server.api (binds 127.0.0.1 only).

The Gemini key never leaves this process. Set ADAPTIVE_RAG_FAKE_LLM=1 to answer with a fake model (zero Gemini calls).
"""
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import library, llm
from rag.answer import CLOSE, OPEN, clean_reply
from rag.evaluate import load_scores
from rag.extract import SUPPORTED
from rag.pipeline import ask_question, compare_question
from rag.router import Router

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "data" / "uploads"
FEEDBACK = ROOT / "data" / "feedback.jsonl"
DIST = ROOT / "web" / "dist"
MAX_UPLOAD_MB = 50
MODES = {"vector": "vector", "keyword": "bm25", "hybrid": "hybrid"}

app = FastAPI(title="Adaptive RAG")


def fake_llm(prompt: str) -> str:
    """Offline stand-in for Gemini: answers from the first context header, empty for anything else (callers fall back)."""
    head = re.search(re.escape(OPEN) + r"\s*\[([^\]\n]+)\]", prompt)
    if not head or "Question:" not in prompt:
        return ""
    context = prompt[prompt.find(OPEN):prompt.rfind(CLOSE)].lower()
    question = prompt.rpartition("Question:")[2].split("Answer:")[0].lower()
    words = set(re.findall(r"[a-z]{5,}", question))
    if not any(w in context for w in words):
        return "NOT_FOUND"  # no long question word in the passages: behave like the real model would
    body = prompt[head.end():prompt.rfind(CLOSE)].split("\n\n[")[0]
    quote = max(re.split(r"(?<=[.!?])\s+|\n+", body), key=lambda s: sum(w in s.lower() for w in words)).strip()
    # one sentence quoted from the top passage and one invented, so the UI shows both a green and a red sentence
    return f"{quote} [{head.group(1)}] This rule was personally approved by an astronaut on the moon."


def _llm():
    return fake_llm if os.environ.get("ADAPTIVE_RAG_FAKE_LLM") == "1" else llm.ask  # read at call time so tests can patch


def _upload_dir(name: str) -> Path:
    return UPLOADS / hashlib.sha1(name.lower().encode("utf-8")).hexdigest()[:12]


def _safe_name(raw: str) -> str:
    p = Path(re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(raw.replace("\\", "/")).name).strip(" .") or "file")
    return p.stem[:100] + p.suffix  # Windows refuses very long paths


def _error(e: Exception) -> dict:
    """What failed, in words a user can act on; never the key itself."""
    msg = str(e)
    if isinstance(e, llm.ModelBusy):
        return {"kind": "busy", "message": msg}
    if "GEMINI_API_KEY" in msg:
        return {"kind": "key", "message": "The model key is not set on the server (GEMINI_API_KEY)."}
    return {"kind": "other", "message": f"Answer generation failed: {msg[:200]}"}


@app.get("/api/collections")
def collections():
    return [{**c, "deletable": not c["builtin"]} for c in library.list_collections()]


@app.get("/api/suggestions")
def suggestions(collection: str = "all"):
    try:
        return library.suggested_questions(collection)
    except KeyError:
        raise HTTPException(404, "Unknown collection")


@app.post("/api/collections")
def add(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = " ".join(name.split())
    if not name:
        raise HTTPException(400, "A collection needs a name")
    if name.lower() in (c["name"].lower() for c in library.list_collections()):
        raise HTTPException(400, f"A collection named '{name}' already exists")  # checked before touching any folder
    tmp = UPLOADS / f".tmp-{uuid.uuid4().hex}"
    tmp.mkdir(parents=True)
    try:
        total, paths = 0, []
        for f in files:
            safe = _safe_name(f.filename or "")
            if Path(safe).suffix.lower() not in SUPPORTED:
                raise HTTPException(400, f"{safe}: only PDF, DOCX, TXT and MD files are supported")
            p, n = tmp / safe, 1
            while p.exists():  # two uploads with the same name both survive
                p, n = tmp / f"{Path(safe).stem}_{n}{Path(safe).suffix}", n + 1
            data = f.file.read()
            total += len(data)
            if total > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"Uploads are limited to {MAX_UPLOAD_MB} MB in total. Upload fewer or smaller files.")
            p.write_bytes(data)
            paths.append(p)
        try:
            res = library.add_collection(name, paths, llm=_llm())
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(500, f"Could not add the collection: {str(e)[:200]}")
        shutil.rmtree(_upload_dir(name), ignore_errors=True)
        tmp.rename(_upload_dir(name))  # originals stay on disk for the PDF viewer
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.delete("/api/collections/{name}")
def delete(name: str):
    try:
        library.delete_collection(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except KeyError:
        raise HTTPException(404, "Unknown collection")
    shutil.rmtree(_upload_dir(name), ignore_errors=True)
    return {"ok": True}


class Ask(BaseModel):
    question: str
    collection: str = "all"
    history: list[str] = []
    mode: str = "auto"
    rerank: bool = False


@app.post("/api/ask")
def ask(q: Ask):
    question = q.question.strip()[:2000]
    if not question:
        raise HTTPException(400, "Ask a question")
    model = _llm()
    router = (lambda _: MODES[q.mode]) if q.mode in MODES else Router(llm=model)
    t0 = time.perf_counter()
    try:
        res = ask_question(q.collection, question, router, model, history=q.history[-5:], rerank=q.rerank)
    except KeyError:
        raise HTTPException(404, "Unknown collection")
    except Exception as e:
        res = {"query": question, "method": None, "chunks": [], "answer": "", "found": False, "error": _error(e)}
    res["answer"] = clean_reply(res.get("answer") or "")
    for s in res.get("verification") or []:
        s["sentence"] = clean_reply(s["sentence"])
    res["elapsed_ms"] = (time.perf_counter() - t0) * 1000
    res["collection"] = q.collection
    return res


class Compare(BaseModel):
    question: str
    collection: str = "all"
    rerank: bool = False


@app.post("/api/compare")
def compare(q: Compare):
    if not q.question.strip():
        raise HTTPException(400, "Ask a question")
    try:
        return compare_question(q.collection, q.question.strip()[:2000], rerank=q.rerank)
    except KeyError:
        raise HTTPException(404, "Unknown collection")


@app.get("/api/scores")
def scores():
    return load_scores()


@app.get("/api/file")
def file(collection: str, name: str):
    """An original document of a collection, only if the collection lists it (no free paths)."""
    match = next((c for c in library.list_collections() if c["name"] == collection), None)
    if not match or name not in (match.get("files") or []):
        raise HTTPException(404, "Unknown file")
    base = library.BUILTIN_SRC if match["builtin"] else _upload_dir(collection)
    path = (base / name).resolve()
    if path.parent != base.resolve() or not path.is_file():
        raise HTTPException(404, "The original file is not stored")
    return FileResponse(path)


class Feedback(BaseModel):
    question: str
    collection: str
    method: str | None = None
    thumb: str


@app.post("/api/feedback")
def feedback(f: Feedback):
    if f.thumb not in ("up", "down"):
        raise HTTPException(400, "thumb must be up or down")
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK.open("a", encoding="utf-8") as out:
        out.write(json.dumps({**f.model_dump(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    return {"ok": True}


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8600")))
