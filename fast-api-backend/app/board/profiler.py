"""Reads the top chunks of a document set and builds a DocProfile (used to compose a dynamic board)."""
from .. import llm
from ..schemas import DocProfile
from ..retrieval.hybrid import retrieve
from ..retrieval.expand import build_context as format_context


def build_profile(doc_ids: list[str]) -> DocProfile:
    probes = ["company overview business model", "financial results revenue costs",
              "risks challenges regulation", "market customers competitors"]
    seen, hits = set(), []
    for q in probes:
        for h in retrieve(q, doc_ids, k=3):
            key = (h["doc_id"], h["page"], h["text"][:50])
            if key not in seen:
                seen.add(key)
                hits.append(h)
    data = llm.chat_json(
        "Profile this business from the excerpts. JSON keys: business_name, industry, stage, "
        "key_topics (list), risks (list), missing_info (list of things a board would need but the document lacks).",
        format_context(hits)[:12000],
    )
    return DocProfile(**{k: v for k, v in data.items() if k in DocProfile.model_fields})
