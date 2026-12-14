"""Stage 1: files -> [{file, page, text}] with 1-based page numbers."""
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


def extract(path) -> list[dict]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        texts = [p.extract_text() or "" for p in PdfReader(path).pages]
    elif ext in (".txt", ".md"):
        texts = path.read_text(encoding="utf-8").split("\f")  # form feed = page break
    elif ext == ".docx":
        # shortcut: docx has no page info, so the whole file is page 1; upgrade if the rulebook uses docx.
        texts = ["\n".join(p.text for p in Document(path).paragraphs)]
    else:
        raise ValueError(f"unsupported file type: {ext}")
    if not any(t.strip() for t in texts):
        raise ValueError("No readable text (scanned PDF)" if ext == ".pdf" else "No readable text in the file")
    return [{"file": path.name, "page": i, "text": t} for i, t in enumerate(texts, 1)]


def extract_dir(folder, skipped: list | None = None) -> list[dict]:
    """Rows for every readable file; unreadable ones (corrupt, encrypted) are skipped and named in `skipped`."""
    rows = []
    for f in sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in SUPPORTED):
        try:
            rows += extract(f)
        except Exception:
            if skipped is None:
                raise
            skipped.append(f.name)
    return rows
