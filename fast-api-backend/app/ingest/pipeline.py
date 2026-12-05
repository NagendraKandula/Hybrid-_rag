"""Runs the full ingestion for one document: parse -> enrich -> structure -> chunk -> index."""
import traceback
from pathlib import Path
from ..db.models import Document, Element as ElementRow
from ..db.session import SessionLocal
from ..structured import store
from .chunk import build_chunks
from .enrich import enrich_figures, enrich_tables, extract_doc_meta
from .index import delete_document_vectors, index_chunks
from .parse import parse_file


def _set(db, doc: Document, **fields) -> None:
    for k, v in fields.items():
        setattr(doc, k, v)
    db.commit()


def cleanup_document(db, doc_id: str) -> None:
    """Removes everything derived from a document (used before re-processing and on delete)."""
    delete_document_vectors(doc_id)
    store.delete_doc_tables(doc_id)
    db.query(ElementRow).filter(ElementRow.doc_id == doc_id).delete()
    db.commit()


def run_ingestion(doc_id: str) -> None:
    db = SessionLocal()
    doc = db.get(Document, doc_id)
    if not doc:
        return
    try:
        cleanup_document(db, doc_id)
        _set(db, doc, status="processing", stage="parse", error=None)
        res = parse_file(doc.path, doc.id)
        if not res.elements:
            raise ValueError("No readable content found in this file.")

        _set(db, doc, stage="enrich", pages=res.pages, ocr_used=res.ocr_used)
        meta = extract_doc_meta(res.elements, doc.filename)
        enrich_tables(res.elements, meta)
        elements = enrich_figures(res.elements)
        _set(db, doc, meta=meta)

        _set(db, doc, stage="structure")
        for i, el in enumerate(e for e in elements if e.type == "table"):
            if el.df is not None and not el.df.empty:
                name, cols = store.register_table(
                    doc.id, i, el.id, el.df, el.page, el.caption or el.section,
                    el.meta.get("units", ""), el.meta.get("currency", ""), el.meta.get("period", ""))
                el.meta.update({"duckdb_table": name, "columns": cols, "rows": len(el.df)})
        for el in elements:
            if el.type in ("table", "figure"):
                db.add(ElementRow(
                    id=el.id, doc_id=doc.id, type=el.type, page=el.page, section=el.section,
                    summary=el.summary, raw_content=el.text if el.type == "table" else "",
                    asset_path=el.image_path, meta=el.meta))
        db.commit()

        _set(db, doc, stage="chunk")
        chunks = build_chunks(doc.filename, elements, meta)

        _set(db, doc, stage="index")
        n = index_chunks(doc.id, doc.filename, chunks)

        _set(db, doc, status="ready", stage="done", chunks=n)
    except Exception as e:
        traceback.print_exc()
        db.rollback()
        _set(db, doc, status="failed", error=str(e)[:500])
    finally:
        db.close()
