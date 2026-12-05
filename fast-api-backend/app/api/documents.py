import shutil
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from ..config import settings
from ..db.models import Document, Element
from ..deps import get_db
from ..ingest.pipeline import cleanup_document
from ..schemas import StatusResponse, UploadResponse
from ..structured import store
from ..workers.tasks import run_ingestion

router = APIRouter(prefix="/documents", tags=["documents"])
ALLOWED = {".pdf", ".docx", ".xlsx", ".xls", ".csv"}


def _status(d: Document) -> StatusResponse:
    return StatusResponse(documentId=d.id, filename=d.filename, status=d.status, stage=d.stage, pages=d.pages,
                          chunks=d.chunks, ocrUsed=d.ocr_used, meta=d.meta or {}, error=d.error)


def _get(db: Session, doc_id: str) -> Document:
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@router.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile, bg: BackgroundTasks, db: Session = Depends(get_db)):
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED)}")

    doc = Document(filename=name)
    db.add(doc)
    db.flush()
    folder = Path(settings.upload_dir) / doc.id
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name

    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_upload_mb * 1024 * 1024:
                out.close()
                shutil.rmtree(folder, ignore_errors=True)
                db.rollback()
                raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
            out.write(chunk)

    doc.path = str(dest)
    db.commit()
    bg.add_task(run_ingestion, doc.id)
    return UploadResponse(documentId=doc.id, filename=name)


@router.get("", response_model=list[StatusResponse])
def list_documents(db: Session = Depends(get_db)):
    return [_status(d) for d in db.query(Document).order_by(Document.created_at.desc()).all()]


@router.get("/{doc_id}/status", response_model=StatusResponse)
def status(doc_id: str, db: Session = Depends(get_db)):
    return _status(_get(db, doc_id))


@router.get("/{doc_id}/elements")
def elements(doc_id: str, type: str | None = None, db: Session = Depends(get_db)):
    _get(db, doc_id)
    q = db.query(Element).filter(Element.doc_id == doc_id)
    if type:
        q = q.filter(Element.type == type)
    out = []
    for e in q.order_by(Element.page).all():
        item = {"id": e.id, "type": e.type, "page": e.page, "section": e.section, "summary": e.summary,
                "meta": {k: v for k, v in (e.meta or {}).items() if k != "columns"}}
        if e.type == "table":
            item["columns"] = (e.meta or {}).get("columns", [])
            item["markdown"] = e.raw_content
        if e.asset_path:
            item["assetUrl"] = f"/documents/{doc_id}/assets/{Path(e.asset_path).name}"
        out.append(item)
    return out


@router.get("/{doc_id}/tables/{element_id}")
def table_rows(doc_id: str, element_id: str, limit: int = 200, db: Session = Depends(get_db)):
    el = db.get(Element, element_id)
    if not el or el.doc_id != doc_id or el.type != "table":
        raise HTTPException(404, "Table not found")
    name = (el.meta or {}).get("duckdb_table")
    if not name:
        raise HTTPException(404, "Table has no structured data")
    return {"table": name, "units": el.meta.get("units"), "currency": el.meta.get("currency"),
            **store.get_table_rows(name, min(limit, 1000))}


@router.get("/{doc_id}/assets/{filename}")
def asset(doc_id: str, filename: str):
    base = (Path(settings.assets_dir) / doc_id).resolve()
    path = (base / filename).resolve()
    if base not in path.parents or not path.is_file():
        raise HTTPException(404, "Asset not found")
    return FileResponse(path)


@router.post("/{doc_id}/reprocess", response_model=UploadResponse)
def reprocess(doc_id: str, bg: BackgroundTasks, db: Session = Depends(get_db)):
    doc = _get(db, doc_id)
    doc.status, doc.stage = "queued", "queued"
    db.commit()
    bg.add_task(run_ingestion, doc.id)
    return UploadResponse(documentId=doc.id, filename=doc.filename, status="queued")


@router.delete("/{doc_id}")
def delete(doc_id: str, db: Session = Depends(get_db)):
    doc = _get(db, doc_id)
    cleanup_document(db, doc.id)
    shutil.rmtree(Path(settings.upload_dir) / doc.id, ignore_errors=True)
    shutil.rmtree(Path(settings.assets_dir) / doc.id, ignore_errors=True)
    db.delete(doc)
    db.commit()
    return {"deleted": doc_id}
