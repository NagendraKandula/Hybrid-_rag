"""Stage 5-6: hybrid retrieval (dense + BM25 + metadata filters), RRF fusion, cross-encoder rerank."""
from functools import lru_cache
from qdrant_client import models
from ..config import settings
from ..ingest.index import get_qdrant, sparse_query, to_sparse_vector
from .. import llm


def _flt(doc_ids: list[str], fiscal_year: int | None = None, type_: str | None = None) -> models.Filter:
    must = [models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))]   # mandatory isolation
    if fiscal_year:
        must.append(models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=fiscal_year)))
    if type_:
        must.append(models.FieldCondition(key="type", match=models.MatchValue(value=type_)))
    return models.Filter(must=must)


def hybrid_search(query: str, doc_ids: list[str], route: str = "text",
                  fiscal_year: int | None = None, limit: int = 30) -> list[dict]:
    qd = get_qdrant()
    if not doc_ids or not qd.collection_exists(settings.qdrant_collection):
        return []

    dense = llm.embed_dense([query], query=True)[0]
    sparse = to_sparse_vector(sparse_query(query))

    # Always search everything; for table/chart questions add extra type-filtered lists so those
    # element types get boosted when RRF merges the rankings.
    filters = [_flt(doc_ids, fiscal_year)]
    if route in ("table", "calculation", "mixed"):
        filters.append(_flt(doc_ids, fiscal_year, "table"))
    if route in ("chart", "mixed"):
        filters.append(_flt(doc_ids, fiscal_year, "figure"))

    prefetch = []
    for f in filters:
        prefetch.append(models.Prefetch(query=dense, using="dense", limit=limit, filter=f))
        prefetch.append(models.Prefetch(query=sparse, using="sparse", limit=limit, filter=f))

    res = qd.query_points(
        settings.qdrant_collection, prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),       # reciprocal rank fusion
        query_filter=filters[0], limit=limit, with_payload=True)
    return [{**p.payload, "score": p.score} for p in res.points]


@lru_cache(maxsize=1)
def _cross_encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=settings.rerank_model)


def rerank(query: str, hits: list[dict]) -> list[dict]:
    if not hits or not settings.enable_rerank:
        return hits
    try:
        scores = list(_cross_encoder().rerank(query, [h["text"] for h in hits]))
        for h, s in zip(hits, scores):
            h["rerank_score"] = float(s)
        return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
    except Exception as e:
        print(f"[rerank] skipped: {e}")
        return hits


def dedupe(hits: list[dict]) -> list[dict]:
    seen, out = set(), []
    for h in hits:
        key = (h["doc_id"], h["type"], h["page"], h["parent_text"][:80])
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def retrieve(query: str, doc_ids: list[str], k: int = 6, route: str = "text",
             fiscal_year: int | None = None) -> list[dict]:
    hits = hybrid_search(query, doc_ids, route, fiscal_year)
    if fiscal_year and len(hits) < 3:                 # year filter too strict -> retry without it
        hits = hybrid_search(query, doc_ids, route, None)
    return dedupe(rerank(query, hits))[:k]
