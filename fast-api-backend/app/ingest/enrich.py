"""Stage 2 (cont.): table understanding, chart understanding, document metadata."""
from .parse import Element
from .. import llm
from ..config import settings
from ..utils import parse_year


def extract_doc_meta(elements: list[Element], filename: str) -> dict:
    sample = "\n".join(e.text for e in elements if e.type == "text")[:3500]
    meta = {"company": "", "fiscal_period": "", "currency": "", "units": "", "status": ""}
    try:
        data = llm.chat_json(
            "From this financial/business document excerpt extract JSON with keys: "
            "company, fiscal_period (e.g. 'FY2024' or 'Q2 2025'), currency (e.g. INR, USD), "
            "units (e.g. 'crore', 'thousands', 'millions', or ''), "
            "status (one of: audited, unaudited, projection, unknown). Use '' when not stated.",
            f"Filename: {filename}\n\n{sample}")
        meta.update({k: str(data.get(k, "") or "") for k in meta})
    except Exception as e:
        print(f"[enrich] doc meta failed: {e}")
    meta["fiscal_year"] = parse_year(meta["fiscal_period"]) or parse_year(filename)
    return meta


def enrich_tables(elements: list[Element], doc_meta: dict) -> None:
    for el in elements:
        if el.type != "table":
            continue
        el.meta.update({"units": doc_meta.get("units", ""), "currency": doc_meta.get("currency", ""),
                        "period": doc_meta.get("fiscal_period", "")})
        try:
            d = llm.chat_json(
                "You describe a table from a business/financial document so it can be found by search. "
                "JSON keys: summary (2-3 sentences: what it shows, column names, row categories), "
                "units (e.g. 'crore','thousands','' if unknown), currency ('' if unknown), "
                "period (reporting period shown, '' if unknown). Do not invent values.",
                f"Caption: {el.caption}\nSection: {el.section}\n\n{el.text[:4000]}")
            el.summary = d.get("summary") or el.caption or el.text[:300]
            for k, mk in (("units", "units"), ("currency", "currency"), ("period", "period")):
                if d.get(k):
                    el.meta[mk] = str(d[k])
        except Exception as e:
            print(f"[enrich] table failed: {e}")
            el.summary = el.caption or el.text[:300]


FIGURE_PROMPT = """Analyse this image from a financial/business document. Return JSON:
{
 "kind": "bar_chart|line_chart|pie_chart|other_chart|table_image|diagram|photo|logo|decorative",
 "informative": true/false,            // false for logos, decorative art, stock photos, icons
 "title": "",
 "description": "2-3 sentences on what it shows",
 "x_axis": "", "y_axis": "", "units": "",
 "series": [ {"label": "", "points": [ {"x": "", "y": 0} ]} ],   // charts only, read values you can see
 "key_takeaway": "one sentence"
}
Only include values that are visibly labelled or clearly readable. Never guess."""


def enrich_figures(elements: list[Element]) -> list[Element]:
    """Classify each figure; drop logos/decoration; extract data from charts."""
    out: list[Element] = []
    for el in elements:
        if el.type != "figure":
            out.append(el)
            continue
        if not settings.enable_vision or not el.image_path:
            continue            # without vision a bare image cannot be searched, so skip it
        try:
            d = llm.vision_json(FIGURE_PROMPT, el.image_path)
        except Exception as e:
            print(f"[enrich] figure failed: {e}")
            continue
        if not d.get("informative", False) or d.get("kind") in ("logo", "decorative", "photo"):
            continue
        el.meta = d
        el.summary = f'{d.get("title", "")}. {d.get("description", "")} Takeaway: {d.get("key_takeaway", "")}'.strip()
        out.append(el)
    return out
