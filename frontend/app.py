import json
import os

import requests
import streamlit as st


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:4000").rstrip("/")

st.set_page_config(
    page_title="Financial Hybrid RAG",
    page_icon="📚",
    layout="wide",
)


# --------------------------------------------------
# API helpers
# --------------------------------------------------

def api_request(method, endpoint, **kwargs):
    """Send an HTTP request to the FastAPI backend."""
    url = f"{API_BASE_URL}{endpoint}"

    try:
        response = requests.request(
            method,
            url,
            timeout=1200,
            **kwargs,
        )

        if not response.ok:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text

            st.error(f"API error ({response.status_code}): {detail}")
            return None

        if response.status_code == 204:
            return {}

        if not response.content:
            return {}

        try:
            return response.json()
        except ValueError:
            return response.text

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Check whether your Docker backend is running."
        )
        return None

    except requests.exceptions.Timeout:
        st.error("The request timed out. Check the backend logs.")
        return None

    except requests.exceptions.RequestException as exc:
        st.error(f"Request failed: {exc}")
        return None


def stream_chat_request(payload):
    """Stream Server-Sent Events from POST /chat/ask/stream."""
    url = f"{API_BASE_URL}/chat/ask/stream"
    current_event = None
    data_lines = []

    try:
        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=1200,
            headers={"Accept": "text/event-stream"},
        ) as response:
            if not response.ok:
                try:
                    detail = response.json()
                except ValueError:
                    detail = response.text
                st.error(f"API error ({response.status_code}): {detail}")
                return

            for raw_line in response.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue

                line = raw_line.rstrip("\r")

                if line == "":
                    if current_event and data_lines:
                        raw_data = "\n".join(data_lines)
                        try:
                            parsed_data = json.loads(raw_data)
                        except ValueError:
                            parsed_data = raw_data
                        yield current_event, parsed_data
                    current_event = None
                    data_lines = []
                    continue

                if line.startswith("event:"):
                    current_event = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].lstrip())

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Check whether your Docker backend is running."
        )
    except requests.exceptions.Timeout:
        st.error("The stream timed out. Check the backend logs.")
    except requests.exceptions.RequestException as exc:
        st.error(f"Stream failed: {exc}")


def get_documents():
    result = api_request("GET", "/documents")
    return result if isinstance(result, list) else []


def display_rows(rows):
    """Display tabular API data cleanly without using pandas."""
    if isinstance(rows, list) and rows:
        if all(isinstance(row, dict) for row in rows):
            for idx, row in enumerate(rows, start=1):
                formatted_pairs = " · ".join(
                    f"**{k}:** {v}" for k, v in row.items()
                )
                st.markdown(f"{idx}. {formatted_pairs}")
            with st.expander("Raw rows JSON"):
                st.json(rows, expanded=False)
        else:
            for idx, row in enumerate(rows, start=1):
                st.markdown(f"{idx}. `{row}`")
    elif isinstance(rows, list):
        st.info("No rows returned.")
    else:
        st.json(rows)


def extract_table_names(table_result):
    """Extract candidate SQL table names from GET /data/tables output."""
    names = []

    def _collect(item):
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
        elif isinstance(item, dict):
            for key in ("tableName", "table_name", "name", "table"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    names.append(val.strip())
                    break
        elif isinstance(item, list):
            for sub in item:
                _collect(sub)

    _collect(table_result)
    # Deduplicate while preserving order.
    return list(dict.fromkeys(names))


def select_documents():
    if not ready_documents:
        st.warning(
            "No completed documents available. "
            "Upload a document and wait for processing to finish."
        )
        return []

    return st.multiselect(
        "Select documents",
        options=list(ready_document_map.keys()),
        format_func=lambda doc_id: (
            f"{ready_document_map[doc_id].get('filename', 'Unknown file')} "
            f"({doc_id[:8]})"
        ),
        default=list(ready_document_map.keys()),
    )


def get_answer_text(result):
    """Extract a readable answer from the chat API response."""
    if isinstance(result, dict):
        for key in ("answer", "response", "content", "text"):
            value = result.get(key)
            if isinstance(value, str):
                return value

        return json.dumps(result, indent=2, ensure_ascii=False, default=str)

    if isinstance(result, str):
        return result

    return json.dumps(result, indent=2, ensure_ascii=False, default=str)


# --------------------------------------------------
# Sidebar and shared data
# --------------------------------------------------

st.sidebar.title("📚 Financial Hybrid RAG")
st.sidebar.caption("Document Intelligence Platform")

if st.sidebar.button("🔄 Refresh documents", use_container_width=True):
    st.rerun()

documents = get_documents()

ready_statuses = ("completed", "ready", "success")
ready_documents = [
    doc
    for doc in documents
    if str(doc.get("status", "")).lower() in ready_statuses
]

document_map = {
    doc["documentId"]: doc
    for doc in documents
    if doc.get("documentId")
}

ready_document_map = {
    doc["documentId"]: doc
    for doc in ready_documents
    if doc.get("documentId")
}

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload Documents",
        "Chat",
        "Search",
        "Data Explorer",
    ],
)

st.sidebar.divider()

health = api_request("GET", "/health")
if isinstance(health, dict) and health.get("ok"):
    st.sidebar.success("Backend connected")
else:
    st.sidebar.error("Backend unavailable")

st.sidebar.caption(f"API: {API_BASE_URL}")


# --------------------------------------------------
# Dashboard
# --------------------------------------------------

if page == "Dashboard":
    st.title("Financial Document Hybrid RAG")
    st.caption("Your AI-powered financial document assistant")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Documents", len(documents))
    col2.metric("Ready Documents", len(ready_documents))

    processing_count = sum(
        1
        for doc in documents
        if str(doc.get("status", "")).lower()
        in ("queued", "processing", "running")
    )
    col3.metric("Processing", processing_count)

    st.divider()
    st.subheader("Uploaded Documents")

    if documents:
        rows = []
        for doc in documents:
            rows.append(
                {
                    "Filename": doc.get("filename"),
                    "Status": doc.get("status"),
                    "Stage": doc.get("stage"),
                    "Pages": doc.get("pages"),
                    "Chunks": doc.get("chunks"),
                    "OCR Used": doc.get("ocrUsed"),
                }
            )

        st.json(rows, expanded=False)

        with st.expander("Document processing details"):
            for doc in documents:
                st.markdown(f"**{doc.get('filename', 'Unknown file')}**")
                st.json(doc)
    else:
        st.info("No documents uploaded yet. Go to Upload Documents.")


# --------------------------------------------------
# Upload Documents
# --------------------------------------------------

elif page == "Upload Documents":
    st.title("📤 Upload Documents")
    st.write(
        "Upload financial documents for parsing, chunking, "
        "embedding, and indexing."
    )

    uploaded_files = st.file_uploader(
        "Choose your documents",
        type=["pdf", "docx", "xlsx", "xls", "csv"],
        accept_multiple_files=True,
    )

    if st.button(
        "Upload Documents",
        type="primary",
        disabled=not uploaded_files,
    ):
        progress = st.progress(0)

        for index, uploaded_file in enumerate(uploaded_files):
            with st.spinner(f"Uploading {uploaded_file.name}..."):
                result = api_request(
                    "POST",
                    "/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type or "application/octet-stream",
                        )
                    },
                )

            if result:
                st.success(
                    f"Uploaded: {result.get('filename', uploaded_file.name)} "
                    f"(ID: {result.get('documentId', 'not returned')})"
                )

            progress.progress((index + 1) / len(uploaded_files))

        st.info(
            "Uploads submitted. Document ingestion runs in the backend. "
            "Refresh the page to check processing status."
        )

    st.divider()
    st.subheader("Existing Documents")

    if documents:
        for doc in documents:
            doc_id = doc.get("documentId")
            if not doc_id:
                continue

            with st.expander(
                f"{doc.get('filename', 'Unknown file')} — "
                f"{doc.get('status', 'unknown')}"
            ):
                st.write(f"Document ID: {doc_id}")
                st.write(f"Stage: {doc.get('stage')}")
                st.write(f"Pages: {doc.get('pages')}")
                st.write(f"Chunks: {doc.get('chunks')}")

                if doc.get("error"):
                    st.error(doc["error"])

                col1, col2 = st.columns(2)

                with col1:
                    if st.button("Check Status", key=f"status_{doc_id}"):
                        result = api_request(
                            "GET",
                            f"/documents/{doc_id}/status",
                        )
                        if result is not None:
                            st.json(result)

                with col2:
                    if st.button("Reprocess", key=f"reprocess_{doc_id}"):
                        result = api_request(
                            "POST",
                            f"/documents/{doc_id}/reprocess",
                        )
                        if result is not None:
                            st.success("Reprocessing submitted.")

                if st.button("Delete Document", key=f"delete_{doc_id}"):
                    st.session_state[f"confirm_delete_{doc_id}"] = True

                if st.session_state.get(f"confirm_delete_{doc_id}", False):
                    st.warning("Are you sure you want to delete this document?")

                    if st.button("Confirm Delete", key=f"confirm_{doc_id}"):
                        result = api_request("DELETE", f"/documents/{doc_id}")
                        if result is not None:
                            st.success("Document deleted.")
                            st.session_state[f"confirm_delete_{doc_id}"] = False
                            st.rerun()
    else:
        st.info("No documents available.")


# --------------------------------------------------
# Chat
# --------------------------------------------------

elif page == "Chat":
    st.title("💬 Chat with your Documents")
    st.caption(
        "Ask questions about your financial documents "
        "using hybrid retrieval and Gemini."
    )

    selected_ids = select_documents()

    if selected_ids:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 2, 1])
        with ctrl_col2:
            use_stream = st.toggle("Stream response (SSE)", value=True)
        with ctrl_col3:
            if st.button("Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("meta"):
                    with st.expander("Plan, sources, and tool calls"):
                        st.json(message["meta"])

        question = st.chat_input(
            "Ask a question about your financial documents..."
        )

        if question:
            st.session_state.chat_history.append(
                {"role": "user", "content": question}
            )

            with st.chat_message("user"):
                st.markdown(question)

            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history[:-1]
            ]

            payload = {
                "question": question,
                "documentIds": selected_ids,
                "history": history,
            }

            with st.chat_message("assistant"):
                if use_stream:
                    answer_placeholder = st.empty()
                    meta = {}
                    final_answer = ""

                    with st.status("Planning retrieval...", expanded=True) as status:
                        for event_name, data in stream_chat_request(payload):
                            if event_name == "plan":
                                meta["plan"] = data
                                route_name = (
                                    data.get("route", "auto")
                                    if isinstance(data, dict)
                                    else "auto"
                                )
                                standalone_q = (
                                    data.get("standalone_question", question)
                                    if isinstance(data, dict)
                                    else question
                                )
                                st.write(
                                    f"**Plan:** route=`{route_name}` · "
                                    f"question: *{standalone_q}*"
                                )
                                status.update(label="Retrieving sources...")

                            elif event_name == "sources":
                                meta["sources"] = data
                                count = len(data) if isinstance(data, list) else 0
                                st.write(f"**Sources found:** {count}")
                                if isinstance(data, list) and data:
                                    for src in data:
                                        st.caption(
                                            f"- {src.get('file')} "
                                            f"(p. {src.get('page')}, "
                                            f"type: {src.get('type')}, "
                                            f"section: {src.get('section')})"
                                        )
                                status.update(label="Generating answer...")

                            elif event_name == "answer":
                                if isinstance(data, dict):
                                    meta.update(
                                        {
                                            k: v
                                            for k, v in data.items()
                                            if k != "answer"
                                        }
                                    )
                                    final_answer = data.get("answer", "")
                                else:
                                    final_answer = str(data)
                                answer_placeholder.markdown(final_answer)

                            elif event_name == "error":
                                err_msg = (
                                    data.get("error")
                                    if isinstance(data, dict)
                                    else str(data)
                                )
                                st.error(f"Stream error: {err_msg}")
                                status.update(
                                    label="Error during generation",
                                    state="error",
                                )

                            elif event_name == "done":
                                status.update(
                                    label="Response complete",
                                    state="complete",
                                    expanded=False,
                                )

                    if final_answer:
                        answer_placeholder.markdown(final_answer)
                        if meta:
                            with st.expander("Plan, sources, and tool calls"):
                                st.json(meta)
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": final_answer,
                                "meta": meta,
                            }
                        )
                else:
                    with st.spinner("Analyzing your documents..."):
                        result = api_request(
                            "POST",
                            "/chat/ask",
                            json=payload,
                        )

                    if result is not None:
                        answer = get_answer_text(result)
                        st.markdown(answer)

                        meta = result if isinstance(result, dict) else {}
                        if meta:
                            with st.expander("Complete response and citations"):
                                st.json(meta)

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "meta": meta,
                            }
                        )


# --------------------------------------------------
# Hybrid Search
# --------------------------------------------------

elif page == "Search":
    st.title("🔎 Hybrid Search")
    st.write(
        "Search your indexed documents using the backend retrieval pipeline."
    )

    selected_ids = select_documents()

    query = st.text_input(
        "Search query",
        placeholder="Example: What was the total revenue in 2025?",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        k = st.number_input(
            "Top K results",
            min_value=1,
            max_value=30,
            value=6,
        )

    with col2:
        route = st.selectbox("Search route", ["text", "table", "all"])

    with col3:
        fiscal_year = st.number_input(
            "Fiscal year (optional)",
            min_value=0,
            max_value=2100,
            value=0,
        )

    if st.button("Search", type="primary"):
        if not query.strip():
            st.warning("Enter a search query.")
        elif not selected_ids:
            st.warning("Select at least one document.")
        else:
            payload = {
                "query": query.strip(),
                "documentIds": selected_ids,
                "k": int(k),
                "route": route,
                "fiscalYear": int(fiscal_year) if fiscal_year else None,
            }

            with st.spinner("Searching documents..."):
                st.session_state["last_search_result"] = api_request(
                    "POST",
                    "/search",
                    json=payload,
                )

    result = st.session_state.get("last_search_result")

    if isinstance(result, dict):
        hits = result.get("hits", [])
        st.success(f"Found {len(hits)} results.")

        for index, hit in enumerate(hits):
            file_name = hit.get("file", "Unknown file")
            page_num = hit.get("page", "?")
            with st.expander(f"{index + 1}. {file_name} — Page {page_num}"):
                st.write(f"**Type:** {hit.get('type')}")
                st.write(f"**Section:** {hit.get('section')}")
                st.write(f"**Score:** {hit.get('score')}")
                st.write(f"**Rerank score:** {hit.get('rerankScore')}")
                st.markdown("**Retrieved content**")
                st.write(hit.get("text", ""))

        with st.expander("Citations"):
            st.json(result.get("citations", []))
    elif result is not None:
        st.json(result)


# --------------------------------------------------
# Data Explorer
# --------------------------------------------------

elif page == "Data Explorer":
    st.title("📊 Financial Data Explorer")
    st.caption(
        "Explore extracted financial tables and run read-only SQL queries."
    )

    selected_ids = select_documents()

    if selected_ids:
        st.subheader("Available Tables")

        table_result = api_request(
            "GET",
            "/data/tables",
            params={"documentIds": ",".join(selected_ids)},
        )

        table_names = []
        if table_result is not None:
            table_names = extract_table_names(table_result)
            with st.expander("Raw tables metadata", expanded=not table_names):
                st.json(table_result)

        st.divider()
        st.subheader("SQL Query")

        if table_names:
            chosen_table = st.selectbox(
                "Quick-fill a table name (optional)",
                options=[""] + table_names,
            )
            if chosen_table and st.button("Use selected table in SQL"):
                st.session_state["sql_query_text"] = (
                    f'SELECT * FROM "{chosen_table}" LIMIT 50'
                )

        if "sql_query_text" not in st.session_state:
            st.session_state["sql_query_text"] = ""

        sql = st.text_area(
            "Enter a SELECT query",
            key="sql_query_text",
            placeholder='SELECT * FROM "your_table_name" LIMIT 50',
            height=120,
        )

        if st.button("Execute SQL", type="primary"):
            cleaned_sql = sql.strip()
            if not cleaned_sql:
                st.warning("Enter a SQL query.")
            elif not cleaned_sql.lower().startswith("select"):
                st.warning("Only SELECT queries are allowed.")
            else:
                payload = {
                    "sql": cleaned_sql,
                    "documentIds": selected_ids,
                }

                with st.spinner("Executing SQL..."):
                    sql_result = api_request(
                        "POST",
                        "/data/sql",
                        json=payload,
                    )

                if sql_result is not None:
                    st.session_state["last_sql_result"] = sql_result

        sql_result = st.session_state.get("last_sql_result")
        if isinstance(sql_result, list):
            display_rows(sql_result)
        elif isinstance(sql_result, dict):
            rows = sql_result.get("rows")
            if isinstance(rows, list):
                st.caption(f"Rows returned: {len(rows)}")
                display_rows(rows)
            with st.expander("Raw SQL response"):
                st.json(sql_result)
        elif sql_result is not None:
            st.write(sql_result)


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Financial Document Hybrid RAG · v0.1.0")