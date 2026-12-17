"""HTTP layer for the React app: no Gemini calls (fake LLM), temp folders for collections and uploads."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag import library, llm
from server import api

DOC = ("Student Handbook\n4.1 Attendance\nStudents need 75 percent attendance in every course.\n"
       "4.2 Medical Leave\nMedical leave needs a certificate from a doctor.\n4.3 Fees\nFees are due every July by bank transfer.\n")


@pytest.fixture
def client(tmp_path, monkeypatch):
    src = tmp_path / "builtin"
    src.mkdir()
    (src / "ref.txt").write_text("Article 1 Name\nThe name is Examplia.\nArticle 2 Capital\nThe capital is Exampleton.\n", encoding="utf-8")
    monkeypatch.setattr(library, "ROOT", tmp_path / "collections")
    monkeypatch.setattr(library, "BUILTIN_SRC", src)
    monkeypatch.setattr(library, "BUILTIN_NAME", "Demo")
    monkeypatch.setattr(api, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(api, "FEEDBACK", tmp_path / "feedback.jsonl")
    monkeypatch.setattr(llm, "ask", api.fake_llm)
    library._cache.clear()
    return TestClient(api.app)


def upload(client, name, files):
    return client.post("/api/collections", data={"name": name}, files=[("files", f) for f in files])


def test_upload_ask_cite_open_file_and_delete(client):
    r = upload(client, "Handbook", [("../../evil:handbook.txt", DOC.encode(), "text/plain"), ("handbook.txt", b"Extra page about parking.", "text/plain")])
    assert r.status_code == 200, r.text
    assert r.json()["files"] == ["evil_handbook.txt", "handbook.txt"]  # path parts and ":" stripped
    cols = {c["name"]: c for c in client.get("/api/collections").json()}
    assert cols["Handbook"]["deletable"] and not cols["Demo"]["deletable"]

    res = client.post("/api/ask", json={"question": "How much attendance do students need?", "collection": "Handbook"}).json()
    assert res["found"] and res["sources"] and "75 percent" in res["answer"] and res["trace"] and res["verification"]
    src = res["sources"][0]
    assert client.get("/api/file", params={"collection": "Handbook", "name": src["file"]}).status_code == 200
    assert client.get("/api/file", params={"collection": "Handbook", "name": "../meta.json"}).status_code == 404

    assert upload(client, "handbook", [("a.txt", DOC.encode(), "text/plain")]).status_code == 400  # duplicate name
    assert client.get("/api/file", params={"collection": "Handbook", "name": src["file"]}).status_code == 200  # still intact
    assert client.delete("/api/collections/Demo").status_code == 400
    assert client.delete("/api/collections/Handbook").status_code == 200
    assert client.get("/api/file", params={"collection": "Handbook", "name": src["file"]}).status_code == 404


def test_upload_limits(client, monkeypatch):
    assert upload(client, "X", [("a.exe", b"x", "application/octet-stream")]).status_code == 400
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0)
    r = upload(client, "Big", [("a.txt", DOC.encode(), "text/plain")])
    assert r.status_code == 413 and "MB" in r.json()["detail"]
    assert not list(api.UPLOADS.glob(".tmp-*"))  # temp folder cleaned up


def test_busy_model_is_reported_not_as_not_found(client, monkeypatch):
    def busy(prompt):
        raise llm.ModelBusy()
    monkeypatch.setattr(llm, "ask", busy)
    res = client.post("/api/ask", json={"question": "What is the capital?", "collection": "Demo", "mode": "keyword"}).json()
    assert res["error"]["kind"] == "busy" and "try again" in res["error"]["message"]


def test_reply_is_sanitised_and_feedback_logged(client, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda p: "The capital is Exampleton ![x](http://evil/x.png) <script>bad()</script>[Article 2, p.1](http://evil)"
                        if "Question:" in p else "")
    res = client.post("/api/ask", json={"question": "What is the capital?", "collection": "Demo", "mode": "keyword"}).json()
    assert "evil" not in res["answer"] and "<script>" not in res["answer"]
    assert client.post("/api/feedback", json={"question": "q", "collection": "Demo", "method": "bm25", "thumb": "up"}).status_code == 200
    assert json.loads(api.FEEDBACK.read_text(encoding="utf-8"))["thumb"] == "up"
    assert client.post("/api/feedback", json={"question": "q", "collection": "Demo", "thumb": "meh"}).status_code == 400


def test_compare_and_scores(client):
    res = client.post("/api/compare", json={"question": "capital", "collection": "Demo"}).json()
    assert set(res) == {"vector", "bm25", "hybrid", "adaptive"}
    assert client.get("/api/scores").status_code == 200


def test_demo_conflict_files_upload_as_a_collection(client):
    demo = sorted((Path(__file__).resolve().parents[1] / "data" / "demo" / "conflicts").glob("*.txt"))
    files = [("files", (p.name, p.read_bytes(), "text/plain")) for p in demo]
    r = client.post("/api/collections", data={"name": "Conflicts demo"}, files=files)
    assert r.status_code == 200, r.text
    listed = next(c for c in client.get("/api/collections").json() if c["name"] == "Conflicts demo")
    assert sorted(listed["files"]) == [p.name for p in demo]
