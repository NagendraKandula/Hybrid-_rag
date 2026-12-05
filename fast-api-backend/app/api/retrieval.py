"""Debug / power endpoints: raw retrieval and read-only SQL over the extracted financial tables."""
from fastapi import APIRouter, HTTPException
from ..retrieval.expand import citations
from ..retrieval.hybrid import retrieve
from ..schemas import SearchRequest, SqlRequest
from ..structured import store

router = APIRouter(tags=["retrieval"])


@router.post("/search")
def search(req: SearchRequest):
    hits = retrieve(req.query, req.documentIds, req.k, req.route, req.fiscalYear)
    return {"hits": [{"file": h["filename"], "page": h["page"], "type": h["type"], "section": h.get("section"),
                      "score": h.get("score"), "rerankScore": h.get("rerank_score"),
                      "text": h["text"][:400], "elementId": h.get("element_id")} for h in hits],
            "citations": citations(hits)}


@router.get("/data/tables")
def tables(documentIds: str):
    return store.list_tables([d for d in documentIds.split(",") if d])


@router.post("/data/sql")
def sql(req: SqlRequest):
    try:
        return store.run_select(req.sql, req.documentIds)
    except ValueError as e:
        raise HTTPException(400, str(e))
