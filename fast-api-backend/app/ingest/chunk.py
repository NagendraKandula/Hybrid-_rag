"""Stage 3: multimodal chunking.
text   -> small child chunks (embedded) + parent section text (given to the LLM)
table  -> ONE chunk, never split: embed summary, return full table
figure -> ONE chunk: embed description + takeaway, return description + extracted data"""
import json
from dataclasses import dataclass, field
from itertools import groupby
from .parse import Element
from ..utils import parse_year

CHILD_WORDS, OVERLAP_WORDS, PARENT_WORDS = 220, 30, 1100


@dataclass
class Chunk:
    type: str
    embed_text: str          # what gets embedded
    text: str                # short text used by the reranker
    parent_text: str         # what the LLM reads
    page: int
    section: str
    element_id: str | None = None
    units: str = ""
    currency: str = ""
    fiscal_year: int | None = None
    asset: str | None = None
    data: str | None = None  # figure JSON
    extra: dict = field(default_factory=dict)


def build_chunks(filename: str, elements: list[Element], doc_meta: dict) -> list[Chunk]:
    chunks: list[Chunk] = []
    doc_year = doc_meta.get("fiscal_year")
    company = doc_meta.get("company") or filename

    for el in elements:
        header = " > ".join(x for x in (company, filename, el.section) if x)
        if el.type == "table":
            period = el.meta.get("period", "")
            chunks.append(Chunk(
                "table", f"{header}\nTable: {el.summary}", el.summary, el.text[:12000], el.page, el.section,
                element_id=el.id, units=el.meta.get("units", ""), currency=el.meta.get("currency", ""),
                fiscal_year=parse_year(period) or doc_year))
        elif el.type == "figure":
            data = json.dumps({k: el.meta.get(k) for k in ("kind", "title", "x_axis", "y_axis", "units", "series")})
            chunks.append(Chunk(
                "figure", f"{header}\nFigure ({el.meta.get('kind', '')}): {el.summary}", el.summary,
                f"{el.summary}\nExtracted data: {data}", el.page, el.section, element_id=el.id,
                units=el.meta.get("units", ""), fiscal_year=doc_year,
                asset=el.image_path.split("/")[-1] if el.image_path else None, data=data))

    texts = [e for e in elements if e.type == "text"]
    for section, group in groupby(texts, key=lambda e: e.section):
        group = list(group)
        words = " ".join(e.text for e in group).split()
        header = " > ".join(x for x in (company, filename, section) if x)
        page_at = _page_lookup(group)
        step = CHILD_WORDS - OVERLAP_WORDS
        for start in range(0, max(len(words), 1), step):
            child = words[start:start + CHILD_WORDS]
            if not child:
                break
            p0 = max(0, start - PARENT_WORDS // 2)
            child_text = " ".join(child)
            chunks.append(Chunk(
                "text", f"{header}\n{child_text}", child_text, " ".join(words[p0:p0 + PARENT_WORDS]),
                page_at(start), section, units=doc_meta.get("units", ""),
                currency=doc_meta.get("currency", ""), fiscal_year=doc_year))
    return chunks


def _page_lookup(group: list[Element]):
    bounds, total = [], 0
    for e in group:
        total += len(e.text.split())
        bounds.append((total, e.page))

    def at(pos: int) -> int:
        for end, page in bounds:
            if pos < end:
                return page
        return bounds[-1][1] if bounds else 1
    return at
