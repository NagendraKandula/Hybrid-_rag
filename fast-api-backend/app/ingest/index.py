"""Stage 4: dense + BM25 sparse embeddings into one Qdrant collection (payload-filtered)."""
import uuid
from functools import lru_cache
from qdrant_client import QdrantClient, models
from ..config import settings
from .. import llm
from .chunk import Chunk


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    if settings.qdrant_url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=60)


@lru_cache(maxsize=1)
def _sparse_model():
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding("Qdrant/bm25")


def sparse_docs(texts: list[str]):
    return list(_sparse_model().embed(texts))


def sparse_query(q: str):
    return next(iter(_sparse_model().query_embed(q)))


def to_sparse_vector(sp) -> models.SparseVector:
    return models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())


def ensure_collection() -> None:
    qd, name = get_qdrant(), settings.qdrant_collection
    if qd.collection_exists(name):
        return
    qd.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=settings.embed_dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for f in ("doc_id", "type"):
        qd.create_payload_index(name, f, models.PayloadSchemaType.KEYWORD)
    qd.create_payload_index(name, "fiscal_year", models.PayloadSchemaType.INTEGER)


def index_chunks(doc_id: str, filename: str, chunks: list[Chunk]) -> int:
    if not chunks:
        return 0
    ensure_collection()
    texts = [c.embed_text for c in chunks]
    dense = llm.embed_dense(texts)
    sparse = sparse_docs(texts)
    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector={"dense": dense[i], "sparse": to_sparse_vector(sparse[i])},
            payload={
                "doc_id": doc_id, "filename": filename, "type": c.type, "page": c.page,
                "section": c.section, "text": c.text, "parent_text": c.parent_text,
                "element_id": c.element_id, "units": c.units, "currency": c.currency,
                "fiscal_year": c.fiscal_year, "asset": c.asset, "data": c.data,
            })
        for i, c in enumerate(chunks)
    ]
    for i in range(0, len(points), 128):
        get_qdrant().upsert(settings.qdrant_collection, points[i:i + 128])
    return len(points)


def delete_document_vectors(doc_id: str) -> None:
    qd = get_qdrant()
    if not qd.collection_exists(settings.qdrant_collection):
        return
    qd.delete(settings.qdrant_collection, models.FilterSelector(filter=models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))
