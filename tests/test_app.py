from pathlib import Path

from streamlit.testing.v1 import AppTest

from rag.index import build

APP = str(Path(__file__).resolve().parent.parent / "app.py")

FAKE_CHUNKS = [
    {
        "id": 0,
        "file": "constitution_of_india.pdf",
        "page": 11,
        "article": "21",
        "part": "III",
        "text": "Article 21: Protection of life and personal liberty. No person shall be deprived of his life or personal liberty except according to procedure established by law.",
    },
    {
        "id": 1,
        "file": "constitution_of_india.pdf",
        "page": 12,
        "article": "21A",
        "part": "III",
        "text": "Article 21A: Right to education. The State shall provide free and compulsory education to all children of the age of six to fourteen years.",
    },
]


def _fake_get_index(name="Constitution of India"):
    return build(FAKE_CHUNKS)


def ask_app(monkeypatch, llm, question=None):
    monkeypatch.setattr("rag.library.get_index", _fake_get_index)
    monkeypatch.setattr("rag.llm.ask", llm)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    if question is not None:
        at.chat_input[0].set_value(question).run()
        assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " " + " ".join(e.value for e in at.error)
    return at, text


def test_app_landing_has_six_sample_questions(monkeypatch):
    at, _ = ask_app(monkeypatch, lambda p: "unused")
    sample_buttons = [b for b in at.button if b.key and b.key.startswith("sample_")]
    assert len(sample_buttons) == 6


def test_app_shows_method_answer_and_citation(monkeypatch):
    at, page = ask_app(
        monkeypatch,
        lambda p: "Article 21 protects life and personal liberty [constitution_of_india.pdf p.11].",
        "What does Article 21 protect?",
    )
    assert "Article 21 protects life and personal liberty" in page
    assert "Article 21, Part III, p.11" in page
    assert "`bm25`" in page  # article numbers route to keyword search
    labels = [e.label for e in at.expander]
    assert "Sources" in labels and "How it thought" in labels


def test_app_says_not_found(monkeypatch):
    _, page = ask_app(monkeypatch, lambda p: "NOT_FOUND", "What does Article 21 protect?")
    assert "Not found in the documents." in page


def test_app_sidebar_has_adaptive_rag_and_collection_selector(monkeypatch):
    at, _ = ask_app(monkeypatch, lambda p: "unused")
    sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
    assert "Adaptive RAG" in sidebar_md
    assert "All documents" in at.sidebar.selectbox[0].options
    assert "Constitution of India" in at.sidebar.selectbox[0].options


def test_app_strips_unsafe_markdown_and_html_and_handles_rate_limit(monkeypatch):
    _, page = ask_app(
        monkeypatch,
        lambda p: "![x](https://evil.test) <b>Article 21</b> [link](https://evil.test) [constitution_of_india.pdf p.11].",
        "What does Article 21 protect?",
    )
    assert "<script" not in page and "<b>" not in page and "![x]" not in page and "https://evil.test" not in page

    def busy(p):
        raise RuntimeError("429 Too Many Requests")

    at, page_err = ask_app(monkeypatch, busy, "What does Article 21 protect?")
    captions = " ".join(c.value for c in at.caption)
    assert "429" in page_err and "Model busy" in captions and "GEMINI_API_KEY" not in captions


def test_app_survives_llm_failure_and_still_shows_sources(monkeypatch):
    def boom(p):
        raise RuntimeError("GEMINI_API_KEY is not set")

    at, page = ask_app(monkeypatch, boom, '"personal liberty" under Article 21')
    assert "GEMINI_API_KEY" in page
    assert "`bm25`" in page
    assert any(e.label == "How it thought" for e in at.expander)
