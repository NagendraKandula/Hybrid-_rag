"""Simple Streamlit frontend for the FastAPI Financial Document RAG backend.

Run:
    pip install streamlit requests pandas
    streamlit run streamlit_app.py
Backend must be running (default http://localhost:4000).
"""
import json
import os
import time

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Financial Doc RAG", page_icon="📊", layout="wide")

DEFAULT_API = os.getenv("RAG_API_URL", "http://localhost:4000")


# ---------------------------------------------------------------- API helpers
def api(path: str) -> str:
    return st.session_state.api_url.rstrip("/") + path


def get_docs() -> list[dict]:
    try:
        r = requests.get(api("/documents"), timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.sidebar.error(f"Backend unreachable: {e}")
        return []


def upload_file(f) -> None:
    r = requests.post(api("/documents/upload"), files={"file": (f.name, f.getvalue())}, timeout=120)
    if r.ok:
        st.sidebar.success(f"Uploaded {f.name}. Ingestion started.")
    else:
        st.sidebar.error(r.json().get("detail", r.text))


def stream_answer(question: str, doc_ids: list[str], history: list[dict]):
    """Yield (event, data) tuples from the SSE endpoint."""
    with requests.post(
        api("/chat/ask/stream"),
        json={"question": question, "documentIds": doc_ids, "history": history},
        stream=True,
        timeout=300,
    ) as r:
        if not r.ok:
            raise RuntimeError(r.json().get("detail", r.text))
        event = None
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event:
                yield event, json.loads(line[5:].strip() or "{}")


# ---------------------------------------------------------------- UI pieces
def render_details(msg: dict) -> None:
    """Citations, plan and tool calls under an assistant answer."""
    if msg.get("grounded") is False:
        st.warning("Some claims could not be verified against the sources.")
        for c in msg.get("unsupportedClaims", []):
            st.caption(f"- {c}")

    cites = msg.get("citations") or []
    if cites:
        with st.expander(f"Sources ({len(cites)})"):
            for c in cites:
                label = f"**{c['file']}**, p.{c['page']} · {c['type']}"
                if c.get("section"):
                    label += f" · {c['section']}"
                st.markdown(label)
                if c.get("assetUrl"):
                    st.image(api(c["assetUrl"]), width=420)

    if msg.get("plan"):
        with st.expander("How it was answered"):
            p = msg["plan"]
            st.markdown(f"**Route:** `{p.get('route')}`  ·  **Fiscal year:** {p.get('fiscal_year') or '-'}")
            st.markdown(f"**Rewritten question:** {p.get('standalone_question')}")
            for t in msg.get("toolCalls", []):
                st.markdown(f"🔧 `{t['tool']}`")
                st.code(json.dumps(t["args"], indent=2), language="json")
                st.caption(f"Result: {t['result']}")


def sidebar() -> list[str]:
    st.sidebar.title("📊 Financial Doc RAG")
    st.sidebar.text_input("Backend URL", key="api_url", value=DEFAULT_API)

    st.sidebar.subheader("Upload")
    files = st.sidebar.file_uploader(
        "PDF, DOCX, XLSX, XLS, CSV", type=["pdf", "docx", "xlsx", "xls", "csv"], accept_multiple_files=True
    )
    if files and st.sidebar.button("Upload & ingest", type="primary"):
        for f in files:
            upload_file(f)
        st.rerun()

    st.sidebar.subheader("Documents")
    if st.sidebar.button("🔄 Refresh"):
        st.rerun()

    docs = get_docs()
    ready, pending = [], False
    for d in docs:
        icon = {"ready": "✅", "failed": "❌"}.get(d["status"], "⏳")
        if d["status"] in ("queued", "processing"):
            pending = True
        label = f"{icon} {d['filename']}"
        if d["status"] == "ready":
            checked = st.sidebar.checkbox(label, value=True, key=f"sel_{d['documentId']}")
            if checked:
                ready.append(d["documentId"])
            st.sidebar.caption(f"{d['pages']} pages · {d['chunks']} chunks")
        else:
            st.sidebar.markdown(label)
            st.sidebar.caption(d["error"] if d["status"] == "failed" else f"stage: {d['stage']}")

    if not docs:
        st.sidebar.info("No documents yet. Upload one above.")

    # auto-refresh while something is still ingesting
    if pending:
        time.sleep(3)
        st.rerun()
    return ready


# ---------------------------------------------------------------- Tabs
def chat_tab(doc_ids: list[str]) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    top = st.columns([6, 1])
    top[0].caption(f"Asking across {len(doc_ids)} selected document(s)." if doc_ids else "Select a ready document in the sidebar.")
    if top[1].button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_details(m)

    q = st.chat_input("Ask about your documents…", disabled=not doc_ids)
    if not q:
        return

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        status = st.status("Thinking…", expanded=False)
        result = None
        try:
            for event, data in stream_answer(q, doc_ids, history):
                if event == "plan":
                    status.update(label=f"Planned ({data.get('route')}), retrieving…")
                elif event == "sources":
                    status.update(label=f"Found {len(data)} sources, generating answer…")
                elif event == "answer":
                    result = data
                elif event == "error":
                    raise RuntimeError(data.get("error"))
            status.update(label="Done", state="complete")
        except Exception as e:
            status.update(label="Failed", state="error")
            st.error(str(e))
            return

        msg = {"role": "assistant", "content": result["answer"], **{k: result.get(k) for k in (
            "citations", "plan", "toolCalls", "grounded", "unsupportedClaims")}}
        st.markdown(msg["content"])
        render_details(msg)
        st.session_state.messages.append(msg)


def documents_tab(doc_ids: list[str]) -> None:
    if not doc_ids:
        st.info("Select a ready document in the sidebar.")
        return
    docs = {d["documentId"]: d for d in get_docs()}
    doc_id = st.selectbox("Document", doc_ids, format_func=lambda i: docs.get(i, {}).get("filename", i))
    d = docs.get(doc_id, {})
    if d.get("meta"):
        with st.expander("Extracted metadata", expanded=True):
            st.json(d["meta"])

    t_tables, t_figs = st.tabs(["Tables", "Charts / figures"])
    try:
        els = requests.get(api(f"/documents/{doc_id}/elements"), timeout=30).json()
    except Exception as e:
        st.error(e)
        return

    with t_tables:
        tables = [e for e in els if e["type"] == "table"]
        if not tables:
            st.caption("No tables extracted.")
        for e in tables:
            with st.expander(f"Page {e['page']} · {e.get('section') or 'table'} — {e['summary'][:80]}"):
                st.caption(e["summary"])
                r = requests.get(api(f"/documents/{doc_id}/tables/{e['id']}"), timeout=30)
                if r.ok:
                    j = r.json()
                    st.caption(f"Units: {j.get('units') or '?'} · Currency: {j.get('currency') or '?'}")
                    cols = j.get("columns")
                    rows = j.get("rows", [])
                    st.dataframe(pd.DataFrame(rows, columns=cols) if cols and rows and not isinstance(rows[0], dict)
                                 else pd.DataFrame(rows), use_container_width=True)
                else:
                    st.markdown(e.get("markdown", ""))

    with t_figs:
        figs = [e for e in els if e["type"] == "figure"]
        if not figs:
            st.caption("No figures extracted.")
        for e in figs:
            st.markdown(f"**Page {e['page']}**: {e['summary']}")
            if e.get("assetUrl"):
                st.image(api(e["assetUrl"]), width=500)


def sql_tab(doc_ids: list[str]) -> None:
    st.caption("Read-only SELECT over the extracted tables.")
    if not doc_ids:
        st.info("Select a ready document in the sidebar.")
        return
    try:
        tables = requests.get(api("/data/tables"), params={"documentIds": ",".join(doc_ids)}, timeout=30).json()
        with st.expander("Available tables"):
            st.json(tables)
    except Exception as e:
        st.error(e)
    sql = st.text_area("SQL", value="SELECT 1", height=120)
    if st.button("Run query"):
        r = requests.post(api("/data/sql"), json={"sql": sql, "documentIds": doc_ids}, timeout=60)
        if r.ok:
            j = r.json()
            rows, cols = j.get("rows", []), j.get("columns")
            st.dataframe(pd.DataFrame(rows, columns=cols) if cols and rows and not isinstance(rows[0], dict)
                         else pd.DataFrame(rows), use_container_width=True)
        else:
            st.error(r.json().get("detail", r.text))


# ---------------------------------------------------------------- main
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API

selected = sidebar()
tab_chat, tab_docs, tab_sql = st.tabs(["💬 Chat", "📄 Documents", "🧮 SQL"])
with tab_chat:
    chat_tab(selected)
with tab_docs:
    documents_tab(selected)
with tab_sql:
    sql_tab(selected)
