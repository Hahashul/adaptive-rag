"""Stage 2b: chunks -> FAISS (vector) + BM25 (keyword) indexes over the same chunks."""
import hashlib
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
_model = None


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def embed(texts: list[str]):
    global _model
    _model = _model or SentenceTransformer(MODEL)
    return _model.encode(texts, normalize_embeddings=True).astype("float32")


@dataclass
class Index:
    chunks: list[dict]
    faiss: faiss.Index
    bm25: BM25Okapi


def index_text(c: dict) -> str:
    """Chunk text with its Article/section label in front, so "Article 21" matches by keyword and by meaning."""
    label = f"Article {c['article']}. {c.get('title') or ''}. " if c.get("article") else f"{c['section']}. " if c.get("section") else f"{c['label']}. {c.get('title') or ''}. " if c.get("label") else ""
    return label + c["text"]


def embed_cached(texts: list[str]):
    """Embeddings are cached on disk by content hash, so re-uploading the same documents is fast."""
    path = Path(__file__).resolve().parent.parent / "cache" / (hashlib.sha1((MODEL + "\0".join(texts)).encode()).hexdigest() + ".npy")
    if path.exists():
        return np.load(path)
    vecs = embed(texts)
    path.parent.mkdir(exist_ok=True)
    np.save(path, vecs)
    return vecs


def build(chunks: list[dict]) -> Index:
    texts = [index_text(c) for c in chunks]
    vecs = embed_cached(texts)
    fx = faiss.IndexFlatIP(vecs.shape[1])  # shortcut: exact search is fine below ~100k chunks
    fx.add(vecs)
    return Index(chunks, fx, BM25Okapi([tokens(t) for t in texts]))


def save(ix: Index, folder) -> None:
    """Write chunks, the FAISS index and the BM25 index to `folder` (our own files; the pickle is never read from outside)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chunks.json").write_text(json.dumps(ix.chunks), encoding="utf-8")
    faiss.write_index(ix.faiss, str(folder / "faiss.index"))
    with open(folder / "bm25.pkl", "wb") as f:
        pickle.dump(ix.bm25, f)


def load(folder) -> Index:
    folder = Path(folder)
    with open(folder / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return Index(json.loads((folder / "chunks.json").read_text(encoding="utf-8")), faiss.read_index(str(folder / "faiss.index")), bm25)


def merge(indexes: list[Index]) -> Index:
    """One searchable index over several: stored vectors are reused (no re-embedding), BM25 is rebuilt."""
    chunks = [{**c, "id": i} for i, c in enumerate(c for ix in indexes for c in ix.chunks)]
    vecs = np.vstack([ix.faiss.reconstruct_n(0, ix.faiss.ntotal) for ix in indexes])
    fx = faiss.IndexFlatIP(vecs.shape[1])
    fx.add(vecs)
    return Index(chunks, fx, BM25Okapi([tokens(index_text(c)) for c in chunks]))
