from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .api import chat, documents, retrieval
from .config import settings
from .db.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    for d in (settings.upload_dir, settings.assets_dir, Path(settings.duckdb_path).parent):
        Path(d).mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(title="Financial Document Hybrid RAG", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])

for r in (documents.router, chat.router, retrieval.router):
    app.include_router(r)


@app.get("/health")
def health():
    return {"ok": True}
