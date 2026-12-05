# streamlit-frontend: Financial Document RAG

Simple Streamlit UI for the `fast-api-backend` hybrid RAG service.
Upload PDF / DOCX / Excel files, chat with them, and get cited, calculated answers (Gemini-powered backend).

## Run

```bash
# 1. start the backend first (see fast-api-backend/README.md)
uvicorn app.main:app --reload --port 4000

# 2. start the frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-frontend.txt
streamlit run streamlit_app.py                 # http://localhost:8501
```

The backend URL defaults to `http://localhost:4000`. Change it in the sidebar, or set it before starting:

```bash
RAG_API_URL=https://your-backend.example.com streamlit run streamlit_app.py
```

Streamlit calls the API from Python (not from the browser), so no CORS changes are needed on the backend.

## Features -> code map

| Feature | What it does | Function in `streamlit_app.py` |
|---|---|---|
| Upload | Send files to the backend; ingestion runs in the background | `upload_file`, `sidebar` |
| Document list | Shows status (queued / processing / ready / failed) and auto-refreshes until ingestion finishes | `get_docs`, `sidebar` |
| Document selection | Tick the ready documents you want to ask about | `sidebar` |
| Chat | Streams progress (plan -> sources -> answer), keeps chat history | `chat_tab`, `stream_answer` |
| Answer details | Citations (with chart images), query route, tool calls, grounding warning | `render_details` |
| Documents tab | Extracted metadata, tables as dataframes, charts | `documents_tab` |
| SQL tab | Read-only SELECT over the extracted tables | `sql_tab` |

## Backend endpoints used

| Method + path | Used for |
|---|---|
| POST `/documents/upload` | Upload a file (multipart `file`) |
| GET `/documents` | List documents and their ingestion status |
| GET `/documents/{id}/elements` | Extracted tables and figures |
| GET `/documents/{id}/tables/{elementId}` | Rows of one extracted table |
| GET `/documents/{id}/assets/{file}` | Chart / figure images |
| POST `/chat/ask/stream` | Chat via SSE: `plan` -> `sources` -> `answer` -> `done` |
| GET `/data/tables?documentIds=a,b` | List structured tables |
| POST `/data/sql` | Run a read-only SELECT |

Available on the backend but not used by this UI yet: `/chat/ask`, `/search`, `/documents/{id}/status`,
`/documents/{id}/reprocess`, `DELETE /documents/{id}`, `/board/compose`, `/simulation/*`.

## Not included yet

- Delete / reprocess buttons for documents
- Board and simulation screens
- Login / multi-user separation (the backend has none yet either)
- Chat history is kept per browser session only, and is lost on refresh
