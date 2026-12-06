# fast-api-backend: Financial Document RAG

Upload PDF / DOCX / Excel / scanned PDF -> multimodal ingestion -> hybrid retrieval -> cited, calculated answers.

## Run

```bash
cp .env.example .env              # set GEMINI_API_KEY, DOCLING_SERVICE_URL, DOCLING_SERVICE_API_KEY (+ QDRANT_URL / QDRANT_API_KEY for Qdrant Cloud)
docker compose up -d              # Qdrant + Postgres (SQLite is the default DB, so Postgres is optional)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 4000      # docs: http://localhost:4000/docs
pytest -q                                      # tests run with a fake LLM and in-memory Qdrant
```

## Remote Docling (IBM watsonx)

PDF/DOCX parsing runs on IBM's servers, so no layout, OCR or table models run on your PC.
Put your trial credentials in `.env`:

```
DOCLING_SERVICE_URL=your_service_url
DOCLING_SERVICE_API_KEY=your_api_key
```

`ingest/parse.py` uses the official `docling-client` SDK (light: no torch). It uploads the file, waits for the job,
downloads the result and feeds the same element-building code as before. If the keys are missing or the service
fails, ingestion falls back to pypdf/pdfplumber (and vision OCR for scans) and shows a warning on the document.
Your documents are sent to IBM, so check their data terms before using confidential files.

## Pipeline -> code map

| Stage | What happens | File |
|---|---|---|
| 1 Ingestion | PDF/DOCX via Docling for IBM watsonx (remote API, runs on IBM's servers), Excel/CSV as dataframes | `ingest/parse.py` |
| 2 Preprocessing | Layout, OCR (remote Docling + vision-OCR fallback for scans), table extraction, continued-table merge, chart understanding (vision LLM), units/currency/period metadata | `ingest/parse.py`, `ingest/enrich.py` |
| 3 Chunking | Text: parent-child + header prefix. Table: never split, summary embedded. Figure: description embedded | `ingest/chunk.py` |
| 4 Indexing | Dense + BM25 -> Qdrant. Tables -> real DuckDB tables. Elements/metadata -> SQL DB | `ingest/index.py`, `structured/store.py`, `ingest/pipeline.py` |
| 5 Retrieval | Dense + BM25 + metadata filters (doc ids mandatory, fiscal year), type boost by route | `retrieval/hybrid.py`, `retrieval/understand.py` |
| 6 Fusion + rerank | RRF in Qdrant, cross-encoder rerank, dedupe | `retrieval/hybrid.py` |
| 7 Generation | One LLM answer from the retrieved context, with optional `sql_query` / `calculate` / `inspect_figure` tools (`ENABLE_TOOLS`); citations; grounding check | `generation/*` |

## Endpoints

| Method + path | Purpose |
|---|---|
| POST `/documents/upload` | multipart `file` -> `{documentId}`; ingestion runs in background |
| GET `/documents` | list documents |
| GET `/documents/{id}/status` | status, stage (parse/enrich/structure/chunk/index), pages, chunks, extracted metadata |
| GET `/documents/{id}/elements?type=table\|figure` | extracted tables and charts (summary, columns, chart data, assetUrl) |
| GET `/documents/{id}/tables/{elementId}` | rows of an extracted table (from DuckDB) |
| GET `/documents/{id}/assets/{file}` | cropped chart/figure image |
| POST `/documents/{id}/reprocess` | re-run ingestion |
| DELETE `/documents/{id}` | removes vectors, DuckDB tables, rows, files |
| POST `/chat/ask` | `{question, documentIds, history}` -> `{answer, citations, grounded, plan, toolCalls}` |
| POST `/chat/ask/stream` | same via SSE: `plan` -> `sources` -> `answer` -> `done` |
| POST `/search` | raw retrieval with scores (debugging / evals) |
| GET `/data/tables?documentIds=a,b` | list structured tables |
| POST `/data/sql` | read-only SELECT over the extracted tables |
| GET `/health` | liveness |

## Test the ingestion on one document

```bash
pip install -r requirements-dev.txt
python scripts/make_sample_docs.py                                   # creates samples/ (PDF with 2 tables + chart, XLSX)
python scripts/inspect_ingestion.py samples/sample_financial_report.pdf --mock     # free, offline, structure only
python scripts/inspect_ingestion.py samples/sample_financial_report.pdf --memory   # real LLM + embeddings, in-memory Qdrant
python scripts/inspect_ingestion.py my_report.pdf                                  # real, temp collection in your Qdrant
python scripts/inspect_ingestion.py my_report.pdf --stage parse                    # stop after one stage
```

It runs parse, enrich, structure (DuckDB), chunk and index one at a time, prints what each stage produced, and
marks PASS / WARN / FAIL. Output goes to `ingestion_report/<file>/` (`tables/*.csv`, `assets/`, `chunks.json`, `report.md`).
Always open the CSVs and compare them with the source PDF: that is the real test of table extraction.
The index stage also searches for phrases taken from its own chunks (a plumbing check, not a quality eval).

## Safety notes

- Every retrieval is filtered by `documentIds` in one place (`hybrid._flt`).
- SQL tool: single SELECT only, table allow-list per request, banned keywords, and DuckDB runs with
  `enable_external_access=false` so SQL cannot read or write files.
- The calculator is an AST evaluator (no `eval`), and the system prompt forbids mental arithmetic.
- Document text is passed as data inside CONTEXT; tools are read-only.

## Not included yet (honest list)

- Real auth / multi-tenant isolation (add `tenant_id` to documents + payload and enforce it in `_flt`)
- Redis queue (ingestion uses FastAPI BackgroundTasks; swap in `workers/tasks.py`)
- MinIO/S3 (files are on local disk under `storage/`)
- Chat history persistence (client sends `history`)
- Chart data is stored as JSON, not as SQL tables
- Not tested here: the live IBM Docling service with a real key (tested against a local fake that follows IBM's submit, poll, result flow), the vision model, the real reranker download.
  Run 5 messy real PDFs through it first: parsing quality sets your quality ceiling.
