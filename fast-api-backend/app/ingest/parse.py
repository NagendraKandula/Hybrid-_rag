"""Stage 1-2: multimodal ingestion + preprocessing.
PDF/DOCX -> Docling for IBM watsonx (REMOTE API: layout, tables, figures, OCR run on IBM's servers,
nothing heavy on this machine). Scanned fallback -> vision OCR.
Excel/CSV -> real dataframes. Output is a flat list of typed Elements."""
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from ..config import settings


@dataclass
class Element:
    type: str                      # text | table | figure
    text: str = ""                 # paragraph text / table markdown
    page: int = 1
    section: str = ""
    caption: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    df: Any = None                 # pandas DataFrame for tables
    image_path: str | None = None  # cropped figure on disk
    summary: str = ""              # filled by enrich
    meta: dict = field(default_factory=dict)


@dataclass
class ParseResult:
    elements: list[Element]
    pages: int
    ocr_used: bool = False
    parser: str = "docling"                       # docling | fallback | sheet
    warnings: list[str] = field(default_factory=list)


def parse_file(path: str, doc_id: str) -> ParseResult:
    ext = Path(path).suffix.lower()
    if ext in (".xlsx", ".xls", ".csv"):
        return _parse_sheet(path)

    try:
        res = _parse_docling(path, doc_id)
    except Exception as e:
        print(f"[parse] docling failed: {e!r}; using fallback")
        res = _parse_fallback(path, ext)
        res.parser = "fallback"
        res.warnings.append(f"Docling service failed ({type(e).__name__}: {str(e)[:150]}); used fallback parser")

    if ext == ".pdf":
        res = _scanned_fallback(path, doc_id, res)
    res.elements = merge_continued_tables(res.elements)
    return res


# ───────────────────────── Docling for IBM watsonx (remote: layout + tables + figures + OCR) ─────────────────────────

def _convert_remote(path: str):
    """Send the file to the Docling service (IBM watsonx) and get back a DoclingDocument.
    The SDK does submit -> poll -> download for us. pip install docling-client (light, no models)."""
    if not settings.docling_service_url or not settings.docling_service_api_key:
        raise RuntimeError("DOCLING_SERVICE_URL / DOCLING_SERVICE_API_KEY are not set in .env")
    from docling.datamodel.service.options import ConvertDocumentsOptions
    from docling.service_client import DoclingServiceClient

    opts = ConvertDocumentsOptions(
        to_formats=["json"],                 # full document structure (pages, tables, pictures)
        do_ocr=settings.enable_ocr,
        do_table_structure=True,
        table_mode="accurate",
        include_images=True,
        images_scale=2.0,
        image_export_mode="placeholder",        # without this, picture images are NOT in the JSON
    )
    with DoclingServiceClient(url=settings.docling_service_url,
                              api_key=settings.docling_service_api_key,
                              job_timeout=settings.docling_timeout) as client:
        return client.convert(Path(path), options=opts).document


def _parse_docling(path: str, doc_id: str) -> ParseResult:
    from docling_core.types.doc import PictureItem, TableItem

    doc = _convert_remote(path)

    assets = Path(settings.assets_dir) / doc_id
    assets.mkdir(parents=True, exist_ok=True)

    elements: list[Element] = []
    stack: list[str] = []
    max_page, fig_n = 1, 0

    for item, _lvl in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else 1
        max_page = max(max_page, page)
        label = str(getattr(item, "label", "")).lower()
        section = " > ".join(stack)

        if isinstance(item, TableItem):
            try:
                md = item.export_to_markdown(doc=doc)
            except TypeError:
                md = item.export_to_markdown()
            try:
                df = item.export_to_dataframe(doc=doc)
            except TypeError:
                df = item.export_to_dataframe()
            cap = item.caption_text(doc) if hasattr(item, "caption_text") else ""
            elements.append(Element("table", md, page, section, cap, df=df))

        elif isinstance(item, PictureItem):
            img = item.get_image(doc)
            if img is None or min(img.size) < 120:       # skip icons / bullets
                continue
            fig_n += 1
            p = assets / f"fig_{fig_n}.png"
            img.save(p)
            cap = item.caption_text(doc) if hasattr(item, "caption_text") else ""
            elements.append(Element("figure", "", page, section, cap, image_path=str(p)))

        elif "section_header" in label or label == "title":
            text = getattr(item, "text", "").strip()
            if text:
                lvl = 1 if label == "title" else max(1, int(getattr(item, "level", 1) or 1))
                stack[lvl - 1:] = [text]

        elif "page_header" in label or "page_footer" in label:
            continue
        else:
            text = getattr(item, "text", "").strip()
            if text:
                elements.append(Element("text", text, page, section))

    return ParseResult(elements, max_page)


# ───────────────────────── Fallbacks ─────────────────────────

def _parse_fallback(path: str, ext: str) -> ParseResult:
    if ext == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(path).pages
        els = [Element("text", (p.extract_text() or "").strip(), i + 1) for i, p in enumerate(pages)]
        els = [e for e in els if e.text]
        els += _pdfplumber_tables(path)      # note: table numbers also appear inside page text (fallback only)
        return ParseResult(els, len(pages))
    if ext == ".docx":
        import docx
        d = docx.Document(path)
        els = [Element("text", p.text.strip(), 1) for p in d.paragraphs if p.text.strip()]
        import pandas as pd
        for t in d.tables:
            rows = [[c.text.strip() for c in r.cells] for r in t.rows]
            if len(rows) > 1:
                df = pd.DataFrame(rows[1:], columns=rows[0])
                els.append(Element("table", df.to_markdown(index=False), 1, df=df))
        return ParseResult(els, 1)
    raise ValueError(f"No fallback parser for {ext}")


def _pdfplumber_tables(path: str) -> list[Element]:
    try:
        import pdfplumber
        import pandas as pd
    except ImportError:
        return []
    out: list[Element] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            for t in page.extract_tables():
                if not t or len(t) < 2 or len(t[0]) < 2:
                    continue
                header = [str(c or f"col_{j}").strip() for j, c in enumerate(t[0])]
                df = pd.DataFrame(t[1:], columns=header)
                out.append(Element("table", df.to_markdown(index=False), i, df=df, meta={"source": "pdfplumber"}))
    return out


def _scanned_fallback(path: str, doc_id: str, res: ParseResult) -> ParseResult:
    """If a PDF still has almost no text, treat it as scanned and transcribe each page with a vision model."""
    text_chars = sum(len(e.text) for e in res.elements if e.type == "text")
    if text_chars >= 80 * max(res.pages, 1) or not settings.enable_vision:
        return res
    import pypdfium2 as pdfium
    from .. import llm

    pdf = pdfium.PdfDocument(path)
    tmp = Path(settings.assets_dir) / doc_id / "_pages"
    tmp.mkdir(parents=True, exist_ok=True)
    els: list[Element] = []
    for i in range(min(len(pdf), 60)):
        p = tmp / f"page_{i + 1}.png"
        pdf[i].render(scale=2).to_pil().save(p)
        txt = llm.vision_text(
            "Transcribe ALL text on this page exactly. Render any table as a markdown table. "
            "Do not summarise or add commentary.", str(p))
        if txt:
            els.append(Element("text", txt, i + 1))
    if els:
        return ParseResult(els + [e for e in res.elements if e.type != "text"], len(pdf), ocr_used=True,
                           parser=res.parser, warnings=res.warnings + ["Scanned PDF: pages transcribed with vision OCR"])
    return res


# ───────────────────────── Excel / CSV ─────────────────────────

def _parse_sheet(path: str) -> ParseResult:
    import pandas as pd
    if path.lower().endswith(".csv"):
        sheets = {"data": pd.read_csv(path)}
    else:
        sheets = pd.read_excel(path, sheet_name=None)
    els = []
    for i, (name, df) in enumerate(sheets.items(), start=1):
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        cols = ", ".join(map(str, df.columns))
        els.append(Element(
            "table", df.head(30).to_markdown(index=False), i, f"Sheet: {name}",
            caption=f"Sheet '{name}' with columns: {cols} ({len(df)} rows)",
            df=df, meta={"source": "excel", "sheet": name}))
    return ParseResult(els, len(sheets), parser="sheet")


# ───────────────────────── Continued tables ─────────────────────────

def merge_continued_tables(elements: list[Element]) -> list[Element]:
    """Glue a table to the previous one when it starts on the next page with identical columns
    and nothing but tables sits between them (typical for long financial statements)."""
    import pandas as pd
    out: list[Element] = []
    for el in elements:
        prev = out[-1] if out else None
        if (el.type == "table" and prev is not None and prev.type == "table"
                and prev.df is not None and el.df is not None
                and el.page == prev.page + 1
                and [str(c) for c in prev.df.columns] == [str(c) for c in el.df.columns]):
            prev.df = pd.concat([prev.df, el.df], ignore_index=True)
            prev.text = prev.df.to_markdown(index=False)
            prev.meta["merged_pages"] = prev.meta.get("merged_pages", [prev.page]) + [el.page]
            continue
        out.append(el)
    return out
