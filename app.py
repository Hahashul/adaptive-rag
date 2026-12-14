"""Run: streamlit run app.py"""
from html import escape
import json
import re
import tempfile
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from rag import library as collections
from rag.answer import clean_reply
import rag.pipeline as pipeline
from rag.evaluate import load_questions, load_scores as load_full_scores
from rag.llm import ask
from rag.router import Router
from rag.search import search

ROOT = Path(__file__).parent
FEEDBACK_PATH = ROOT / "data" / "feedback.jsonl"
MAX_UPLOAD_MB = 50
BUILTIN_NAME = collections.BUILTIN_NAME

METHOD_COLORS = {
    "adaptive": "#D4A853",
    "hybrid": "#58A6FF",
    "vector": "#3FB950",
    "bm25": "#A371F7",
}

METHOD_REASONS = {
    "bm25": "Keyword (BM25) — exact term, section, or quoted phrase",
    "vector": "Vector — conceptual or multi-word question",
    "hybrid": "Hybrid — combined semantic + keyword ranking",
    "compare": "Multi-part — compared across retrieved passages",
    "none": "Greeting — no document search needed",
}

st.set_page_config(
    page_title="Adaptive RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    #MainMenu, footer, [data-testid="stDeployButton"] { display: none; }
    [data-testid="stToolbar"] { visibility: hidden; }
    [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] { visibility: visible !important; }
    header[data-testid="stHeader"] { background: transparent; }
    .main .block-container { padding-top: 1.5rem; padding-bottom: 5rem; }
    .chat-wrap { max-width: 860px; margin: 0 auto; }
    .hero-wrap { max-width: 860px; margin: 2.2rem auto 1.4rem auto; text-align: center; }
    .hero-title { font-size: 2.15rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.35rem; }
    .hero-sub { color: #9BA3B0; font-size: 1rem; margin-bottom: 1.6rem; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse; text-align: right;
        background: #1A202C; border-radius: 1rem; padding: 0.6rem 1rem; margin-left: auto; max-width: 82%;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background: transparent; padding-left: 0; padding-right: 0;
    }
    .cite-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.45rem 0; }
    .cite-chip {
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        background: rgba(212, 168, 83, 0.14); border: 1px solid rgba(212, 168, 83, 0.45);
        color: #F3D08A; font-size: 0.8rem; font-weight: 500;
    }
    .meta-row { display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; margin: 0.25rem 0 0.6rem 0; }
    .meta-badge {
        display: inline-block; padding: 0.14rem 0.5rem; border-radius: 0.35rem;
        background: #1E2430; border: 1px solid #2E3646; color: #AEB8C4; font-size: 0.76rem;
    }
    .not-found-box {
        padding: 0.9rem 1.1rem; border-radius: 0.6rem;
        background: rgba(155, 163, 176, 0.08); border: 1px solid rgba(155, 163, 176, 0.25);
        color: #D0D7DE; margin-bottom: 0.5rem;
    }
    .source-passage {
        font-size: 0.91rem; line-height: 1.55; color: #E6EDF3;
        background: #0D1117; padding: 0.75rem 0.9rem; border-radius: 0.5rem;
        border: 1px solid #262C36; margin-bottom: 0.6rem;
    }
    .source-passage mark {
        background: rgba(212, 168, 83, 0.32); color: #FFF3D1;
        padding: 0.05rem 0.2rem; border-radius: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _highlight(text: str, query: str) -> str:
    words = sorted({w for w in re.findall(r"[A-Za-z0-9]{3,}", query)}, key=len, reverse=True)
    safe = escape(text)
    if not words:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    return pattern.sub(r"<mark>\1</mark>", safe)


def _format_citation(file: str, page: int, chunks: list[dict]) -> str:
    match = next((c for c in chunks if c.get("file") == file and c.get("page") == page), {})
    article, part = match.get("article"), match.get("part")
    label = match.get("label") or match.get("section")
    if article and part:
        return f"Article {article}, Part {part}, p.{page}"
    if label:
        return f"{file}, {label}, p.{page}"
    if article:
        return f"Article {article}, p.{page}"
    return f"{file}, p.{page}"


def _make_router(mode: str):
    mapping = {"Vector": "vector", "Keyword": "bm25", "Hybrid": "hybrid"}
    if mode in mapping:
        return lambda _: mapping[mode]
    return Router(llm=ask)


def _log_feedback(question: str, collection: str, method: str, thumb: str) -> None:
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {"question": question, "collection": collection, "method": method, "thumb": thumb,
             "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _run_ask(index, question: str, history: list[str], mode: str, rerank: bool, collection: str) -> dict:
    cache = st.session_state.setdefault("answer_cache", {})
    key = (question.strip().lower(), collection, mode, rerank)
    if not history and key in cache:
        return cache[key]
    t0 = time.perf_counter()
    router = _make_router(mode)
    try:
        res = pipeline.ask_question(index, question, router, ask, history=history, rerank=rerank)
        out = {**res, "collection": collection, "elapsed_ms": (time.perf_counter() - t0) * 1000, "error": None}
        if not history:
            cache[key] = out
        return out
    except Exception as e:
        method, chunks = "hybrid", []
        try:
            method = router(question)
            chunks = search(index, question, method, rerank=rerank)
        except Exception:
            pass
        return {"method": method, "chunks": chunks, "answer": "", "citations": [], "found": False,
                "collection": collection, "elapsed_ms": (time.perf_counter() - t0) * 1000, "error": str(e)}


def _stream_words(text: str):
    words = text.split(" ")
    delay = min(0.004, 1.5 / max(1, len(words)))
    for tok in words:
        yield tok + " "
        time.sleep(delay)


def _render_answer_block(question: str, res: dict, msg_key: str, stream: bool = False):
    chunks = res.get("chunks", [])
    route = res.get("route") or {}
    method = res.get("method", "hybrid")
    strategy = route.get("strategy") or method
    if res.get("corrected_query"):
        st.caption(f"Showing results for *{res['corrected_query']}*")
    if res.get("error"):
        err = res["error"]
        st.error(f"Could not generate an answer: {err}")
        if "GEMINI_API_KEY" in err:
            st.caption("Set `GEMINI_API_KEY` in your environment or `.env` file. Retrieved passages are shown below.")
        elif "429" in err or "503" in err or "rate" in err.lower() or "quota" in err.lower():
            st.caption("Model busy, please try again in a moment. Retrieved passages are shown below.")
        else:
            st.caption("Answer generation failed; retrieved passages are shown below.")
    elif method == "none":
        st.markdown(clean_reply(res.get("answer") or "Hello! Ask a question about your selected documents."))
    elif not res.get("found"):
        st.markdown(
            '<div class="not-found-box"><strong>Not found in the documents.</strong><br>'
            "No passage in the selected collection clearly answers this question. Try another phrasing or inspect the retrieved passages below.</div>",
            unsafe_allow_html=True,
        )
    else:
        clean_answer = clean_reply(res["answer"])
        if stream:
            st.write_stream(_stream_words(clean_answer))
        else:
            st.markdown(clean_answer)

        sources = res.get("sources") or [
            {"label": _format_citation(f, p, chunks), "file": f, "page": p} for f, p in res.get("citations", [])
        ]
        if sources:
            chips = "".join(f'<span class="cite-chip">{escape(s["label"])}</span>' for s in sources)
            st.markdown(f'<div class="cite-row">{chips}</div>', unsafe_allow_html=True)

        related = res.get("related_articles") or res.get("related")
        if related:
            labels = [r["label"] if isinstance(r, dict) else str(r) for r in related]
            st.caption(f"Related: {', '.join(labels)}")

    ms = res.get("elapsed_ms", 0.0)
    col_name = res.get("collection", BUILTIN_NAME)
    label_badge = f"{strategy} (`{method}`)" if strategy != method else f"`{method}`"
    st.markdown(
        f'<div class="meta-row">'
        f'<span class="meta-badge">{escape(col_name)}</span>'
        f'<span class="meta-badge">Method: {label_badge}</span>'
        f'<span class="meta-badge">{ms:.0f} ms</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if res.get("found") and res.get("answer"):
        c_copy, c_up, c_down, _ = st.columns([1.1, 0.7, 0.7, 5])
        with c_copy:
            with st.popover("📋 Copy"):
                st.code(clean_reply(res["answer"]), language=None)
        if c_up.button("👍", key=f"up_{msg_key}"):
            st.session_state.feedback[msg_key] = "up"
            _log_feedback(question, col_name, method, "up")
        if c_down.button("👎", key=f"down_{msg_key}"):
            st.session_state.feedback[msg_key] = "down"
            _log_feedback(question, col_name, method, "down")
        if msg_key in st.session_state.feedback:
            st.caption("Feedback saved.")

    if res.get("found") and chunks:
        with st.expander("Sources"):
            cited_set = set(res.get("citations", []))
            shown = [c for c in chunks if (c.get("file"), c.get("page")) in cited_set] or chunks[:2]
            for c in shown:
                st.caption(_format_citation(c.get("file", ""), c.get("page", 1), chunks))
                st.markdown(f'<div class="source-passage">{_highlight(c["text"], question)}</div>', unsafe_allow_html=True)

    with st.expander("How it thought"):
        route_reason = route.get("reason") or METHOD_REASONS.get(method, method)
        conf = route.get("confidence")
        conf_txt = f" · confidence `{conf:.2f}`" if isinstance(conf, (int, float)) else ""
        st.markdown(f"**Strategy:** `{strategy}` (`{method}`) — {route_reason}{conf_txt}")
        if res.get("corrected_query"):
            st.caption(f"Showing results for: {res['corrected_query']}")
        if res.get("query") and res["query"] != question:
            st.caption(f"Searched: {res['query']}")
        st.caption(f"Time taken: {ms:.0f} ms")
        for rank, c in enumerate(chunks, 1):
            score = c.get("score")
            score_txt = f" · score `{score:.3f}`" if isinstance(score, (int, float)) else ""
            st.markdown(f"**#{rank}** · {_format_citation(c.get('file', ''), c.get('page', 1), chunks)}{score_txt}")
            st.caption(c["text"][:240] + ("..." if len(c["text"]) > 240 else ""))


# --- Session state ---
if "sessions" not in st.session_state:
    st.session_state.sessions = [{"title": "New chat", "messages": []}]
if "active_session" not in st.session_state:
    st.session_state.active_session = 0
if "feedback" not in st.session_state:
    st.session_state.feedback = {}
if "show_upload" not in st.session_state:
    st.session_state.show_upload = False
if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = None

cols = collections.list_collections()
col_names = ["All documents"] + [c["name"] for c in cols]
default_col_idx = 1 if len(col_names) > 1 else 0

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 📚 Adaptive RAG")
    st.caption("Ask your documents")
    page = st.radio("Navigation", ["Chat", "Compare", "Scores"], label_visibility="collapsed")

    sel_col, del_col = st.columns([5, 1])
    selected_collection = sel_col.selectbox("Collection", col_names, index=default_col_idx)
    selected_meta = next((c for c in cols if c["name"] == selected_collection), None)
    if selected_meta and not selected_meta.get("builtin"):
        if del_col.button("🗑️", key="del_col_btn", help=f"Delete {selected_collection}"):
            st.session_state.confirm_delete = selected_collection

    if st.session_state.confirm_delete == selected_collection and selected_meta and not selected_meta.get("builtin"):
        st.warning(f"Delete **{selected_collection}**?")
        c_yes, c_no = st.columns(2)
        if c_yes.button("Delete", type="primary", use_container_width=True):
            collections.delete_collection(selected_collection)
            st.session_state.confirm_delete = None
            st.rerun()
        if c_no.button("Cancel", use_container_width=True):
            st.session_state.confirm_delete = None
            st.rerun()

    if st.button("+ Add documents", use_container_width=True):
        st.session_state.show_upload = not st.session_state.show_upload

    if st.session_state.show_upload:
        with st.container(border=True):
            new_name = st.text_input("Collection name", max_chars=60, placeholder="e.g. Policy Handbook")
            files = st.file_uploader(
                "Upload PDF, DOCX, TXT, or MD (max 50 MB total)",
                type=["pdf", "docx", "txt", "md"],
                accept_multiple_files=True,
            )
            if st.button("Index collection", type="primary", use_container_width=True):
                total_bytes = sum(getattr(f, "size", len(f.getvalue())) for f in (files or []))
                if not new_name.strip():
                    st.error("A collection needs a name")
                elif not files:
                    st.error("Upload at least one file.")
                elif total_bytes > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f"Total upload size exceeds {MAX_UPLOAD_MB} MB. Upload fewer or smaller files.")
                else:
                    prog = st.progress(0, text="Reading files...")
                    try:
                        with tempfile.TemporaryDirectory() as tmp:
                            paths = []
                            for f in files:
                                raw = Path(f.name).name
                                safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw).strip() or "file"
                                p = Path(tmp) / safe
                                n = 1
                                while p.exists():
                                    p = Path(tmp) / f"{Path(safe).stem}_{n}{Path(safe).suffix}"
                                    n += 1
                                p.write_bytes(f.getvalue())
                                paths.append(p)
                            res_add = collections.add_collection(
                                new_name.strip(),
                                paths,
                                progress=lambda stage, frac: prog.progress(int(frac * 100), text=stage),
                                llm=ask,
                            )
                        if res_add.get("skipped"):
                            skipped_names = ", ".join(s["file"] for s in res_add["skipped"])
                            st.warning(f"Skipped unreadable files: {skipped_names}")
                        st.session_state.show_upload = False
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not add collection: {e}")

    st.divider()
    if st.button("+ New chat", use_container_width=True):
        if st.session_state.sessions[st.session_state.active_session]["messages"]:
            st.session_state.sessions.insert(0, {"title": "New chat", "messages": []})
            st.session_state.active_session = 0
        st.rerun()

    st.markdown("**Chats**")
    for idx, sess in enumerate(st.session_state.sessions[:8]):
        label = sess["title"][:30] + ("..." if len(sess["title"]) > 30 else "")
        kind = "primary" if idx == st.session_state.active_session else "secondary"
        if st.button(label, key=f"sess_{idx}", type=kind, use_container_width=True):
            st.session_state.active_session = idx
            st.rerun()

    st.divider()
    st.markdown("**Settings**")
    search_mode = st.selectbox("Search method", ["Auto", "Vector", "Keyword", "Hybrid"], index=0)
    use_rerank = st.toggle("Rerank passages", value=False)

# --- Index loading ---
target_key = "all" if selected_collection == "All documents" else selected_collection
with st.spinner(f"Loading {selected_collection}..."):
    index = collections.get_index(target_key)

chunk_count = len(index.chunks)
page_count = len({(c.get("file"), c.get("page")) for c in index.chunks})

# --- Pages ---
if page == "Chat":
    current = st.session_state.sessions[st.session_state.active_session]
    messages = current["messages"]
    pending_prompt = None

    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
    if not messages:
        st.markdown(
            f'<div class="hero-wrap"><div class="hero-title">{escape(selected_collection)}</div>'
            f'<div class="hero-sub">{chunk_count} chunks · {page_count} pages · Grounded answers with citations</div></div>',
            unsafe_allow_html=True,
        )
        suggestions = collections.suggested_questions(target_key)
        q_cols = st.columns(2)
        for i, q in enumerate(suggestions[:6]):
            if q_cols[i % 2].button(q, key=f"sample_{i}", use_container_width=True):
                pending_prompt = q

    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_answer_block(msg["question"], msg["result"], msg_key=f"{st.session_state.active_session}_{i}")

    typed = st.chat_input(f"Ask about {selected_collection}...")
    prompt = pending_prompt or (typed.strip() if typed and typed.strip() else None)

    if prompt:
        history = [m["content"] for m in messages if m["role"] == "user"]
        if not messages:
            current["title"] = prompt
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner(f"Searching {selected_collection}..."):
                res = _run_ask(index, prompt, history=history, mode=search_mode, rerank=use_rerank, collection=selected_collection)
            _render_answer_block(prompt, res, msg_key=f"{st.session_state.active_session}_{len(messages)}", stream=True)
        messages.append({"role": "assistant", "question": prompt, "result": res})
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Compare":
    st.markdown(f"## Compare Retrieval Methods · {selected_collection}")
    st.caption("Run one question across Vector, BM25, Hybrid, and Adaptive side by side.")
    cmp_q = st.text_input("Question to compare", placeholder=f"Ask a question about {selected_collection}...", key="compare_input")
    if st.button("Compare methods", type="primary") and cmp_q.strip():
        with st.spinner("Comparing vector, BM25, hybrid, and adaptive..."):
            cmp_res = pipeline.compare_question(index, cmp_q.strip(), Router(llm=ask), rerank=use_rerank)
        c_cols = st.columns(4)
        for col, method in zip(c_cols, ("vector", "bm25", "hybrid", "adaptive")):
            entry = cmp_res[method]
            with col:
                st.markdown(f"### {method.upper()}")
                label = f"{entry['ms']:.0f} ms"
                if method == "adaptive" and entry.get("method"):
                    label += f" · `{entry['method']}`"
                st.caption(label)
                for rank, c in enumerate(entry["chunks"], 1):
                    score = c.get("score")
                    score_txt = f" (`{score:.3f}`)" if isinstance(score, (int, float)) else ""
                    st.markdown(f"**#{rank}** {_format_citation(c.get('file', ''), c.get('page', 1), entry['chunks'])}{score_txt}")
                    st.caption(c["text"][:150] + ("..." if len(c["text"]) > 150 else ""))

else:  # Scores
    st.markdown(f"## Evaluation Scores · {selected_collection}")
    if selected_collection not in (BUILTIN_NAME, "All documents"):
        st.info(
            f"**No evaluation yet for {selected_collection}.**\n\n"
            f"Hand-written ground-truth evaluation is currently available for **{BUILTIN_NAME}**."
        )
        st.stop()

    all_scores = load_full_scores()
    splits = [s for s in ("test", "dev") if s in all_scores]
    if not splits:
        st.info("No saved evaluation scores found yet. Run `python -m rag.evaluate test` to generate them.")
        st.stop()

    split = st.radio("Dataset split", splits, horizontal=True)
    scores = all_scores[split]
    methods = [m for m in ("vector", "bm25", "hybrid", "adaptive") if m in scores]
    fixed = [m for m in ("vector", "bm25", "hybrid") if m in scores]

    best_hit = max(scores[m]["hit@5"] for m in methods)
    best_mrr = max(scores[m]["mrr"] for m in methods)
    avbf = scores.get("adaptive_vs_best_fixed") or {}
    best_fixed_hit = avbf.get("best_fixed_hit@5", max((scores[m]["hit@5"] for m in fixed), default=best_hit))
    adaptive_hit = avbf.get("adaptive_hit@5", scores.get("adaptive", {}).get("hit@5", best_hit))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Hit@5", f"{best_hit:.1%}")
    m2.metric("Best MRR", f"{best_mrr:.3f}")
    if "not_found" in scores:
        nf = scores["not_found"]
        m3.metric("Not-Found Accuracy", f"{nf['accuracy']:.0%}", f"{nf.get('n', 0)} questions")
    else:
        m3.metric("Not-Found Accuracy", "—", "no LLM eval")
    best_fixed_name = avbf.get("best_fixed", "best fixed")
    m4.metric(f"Adaptive vs {best_fixed_name}", f"{adaptive_hit:.1%}", f"{(adaptive_hit - best_fixed_hit):+.1%}")

    if "router_accuracy" in scores:
        ra = scores["router_accuracy"]
        if isinstance(ra, dict):
            st.metric("Router Accuracy", f"{ra['accuracy']:.1%}", f"{ra.get('correct', 0)}/{ra.get('n', 0)} questions")
        else:
            st.metric("Router Accuracy", f"{ra:.1%}")
    elif "router" in scores:
        r_info = scores["router"]
        st.caption(f"Router stats: {r_info.get('unruled', 0)} unruled questions, {r_info.get('llm_calls', 0)} LLM calls")

    color_scale = alt.Scale(domain=list(METHOD_COLORS.keys()), range=list(METHOD_COLORS.values()))

    acc_rows = []
    for m in methods:
        acc_rows.append({"Method": m, "Metric": "Hit@5", "Score": scores[m]["hit@5"]})
        acc_rows.append({"Method": m, "Metric": "MRR", "Score": scores[m]["mrr"]})
    acc_chart = (
        alt.Chart(pd.DataFrame(acc_rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            xOffset="Method:N",
            color=alt.Color("Method:N", scale=color_scale),
            tooltip=["Method", "Metric", alt.Tooltip("Score:Q", format=".3f")],
        )
        .properties(height=300, title="Hit@5 and MRR by Method")
    )

    lat_rows = [{"Method": m, "Mean (ms)": scores[m]["mean_ms"], "p95 (ms)": scores[m]["p95_ms"]} for m in methods]
    lat_chart = (
        alt.Chart(pd.DataFrame(lat_rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Method:N", sort=methods, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Mean (ms):Q", title="Mean latency (ms)"),
            color=alt.Color("Method:N", scale=color_scale, legend=None),
            tooltip=["Method", alt.Tooltip("Mean (ms):Q", format=".1f"), alt.Tooltip("p95 (ms):Q", format=".1f")],
        )
        .properties(height=300, title="Mean Response Time (ms)")
    )

    c_left, c_right = st.columns(2)
    c_left.altair_chart(acc_chart, use_container_width=True)
    c_right.altair_chart(lat_chart, use_container_width=True)

    if "by_type" in scores and scores["by_type"]:
        st.markdown("### Hit@5 by Question Type")
        type_rows = [
            {"Type": q_type, "Method": m, "Hit@5": vals[m]}
            for q_type, vals in scores["by_type"].items()
            for m in methods if m in vals
        ]
        if type_rows:
            type_chart = (
                alt.Chart(pd.DataFrame(type_rows))
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Type:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Hit@5:Q", scale=alt.Scale(domain=[0, 1])),
                    xOffset="Method:N",
                    color=alt.Color("Method:N", scale=color_scale),
                    tooltip=["Type", "Method", alt.Tooltip("Hit@5:Q", format=".2f")],
                )
                .properties(height=260)
            )
            st.altair_chart(type_chart, use_container_width=True)

    st.markdown("### Per-Question Results")
    if "per_question" in scores:
        df_q = pd.DataFrame(scores["per_question"])
        if "hit" in df_q.columns:
            styled = df_q.style.apply(
                lambda row: ["background-color: rgba(248, 81, 73, 0.22)" if not row["hit"] else "" for _ in row],
                axis=1,
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
        else:
            st.dataframe(df_q, use_container_width=True, hide_index=True)
    else:
        if st.button("Run per-question breakdown", key="run_per_q"):
            q_rows = [r for r in load_questions(split) if r["expect_found"]]
            router = Router()
            table_rows = []
            for r in q_rows:
                m = router(r["question"])
                got = search(index, r["question"], m, 5, rerank=use_rerank)
                hit_rank = next((i for i, c in enumerate(got, 1) if c.get("article") in (r["articles"] or [])), None)
                table_rows.append({
                    "Question": r["question"],
                    "Expected": ", ".join(r["articles"] or []),
                    "Method": m,
                    "Rank@5": hit_rank if hit_rank else "MISS",
                    "Status": "Hit" if hit_rank else "Miss",
                })
            df_q = pd.DataFrame(table_rows)
            styled = df_q.style.apply(
                lambda row: ["background-color: rgba(248, 81, 73, 0.22)" if row["Status"] == "Miss" else "" for _ in row],
                axis=1,
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
        else:
            st.caption(f"Click above to check individual `{split}` questions and highlight any misses.")
