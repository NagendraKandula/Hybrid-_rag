"""Remote Docling (IBM watsonx): the parse loop is tested with a real DoclingDocument but a fake service client."""
import pytest
from PIL import Image
from docling_core.types.doc import (BoundingBox, DocItemLabel, DoclingDocument, ImageRef, ProvenanceItem, Size)
from docling_core.types.doc.document import TableCell, TableData

from app.config import settings
from app.ingest import parse as parse_mod


def _prov(page):
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 1))


def _make_doc() -> DoclingDocument:
    doc = DoclingDocument(name="report")
    for n in (1, 2):
        doc.add_page(page_no=n, size=Size(width=600, height=800))
    doc.add_heading("Annual Report FY2024", level=1, prov=_prov(1))
    doc.add_text(label=DocItemLabel.TEXT, text="Revenue grew strongly this year.", prov=_prov(1))
    rows = [["Segment", "Revenue"], ["Retail", "500"], ["Cloud", "300"]]
    cells = [TableCell(text=v, start_row_offset_idx=r, end_row_offset_idx=r + 1,
                       start_col_offset_idx=c, end_col_offset_idx=c + 1, column_header=(r == 0))
             for r, row in enumerate(rows) for c, v in enumerate(row)]
    doc.add_table(data=TableData(num_rows=3, num_cols=2, table_cells=cells), prov=_prov(2))
    doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (400, 300), "white"), dpi=72), prov=_prov(2))
    doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (40, 40), "white"), dpi=72), prov=_prov(2))  # icon
    return doc


class FakeClient:
    seen = {}

    def __init__(self, url, api_key="", **kw):
        FakeClient.seen = {"url": url, "api_key": api_key, **kw}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def convert(self, source, options=None, **kw):
        FakeClient.seen["source"] = str(source)
        FakeClient.seen["options"] = options
        return type("R", (), {"document": _make_doc()})()


def test_remote_docling_builds_elements(tmp_path, monkeypatch):
    import docling.service_client as sc
    monkeypatch.setattr(sc, "DoclingServiceClient", FakeClient)
    monkeypatch.setattr(settings, "docling_service_url", "https://example.ibm/docling")
    monkeypatch.setattr(settings, "docling_service_api_key", "k-123")
    monkeypatch.setattr(settings, "assets_dir", str(tmp_path / "assets"))

    res = parse_mod._parse_docling("whatever.pdf", "docX")
    assert res.pages == 2 and res.parser == "docling"
    kinds = [e.type for e in res.elements]
    assert kinds == ["text", "table", "figure"]                    # icon (40px) skipped
    assert res.elements[0].section == "Annual Report FY2024"
    tbl = res.elements[1]
    assert tbl.page == 2 and list(tbl.df.columns) == ["Segment", "Revenue"] and len(tbl.df) == 2
    assert res.elements[2].image_path.endswith("fig_1.png")

    seen = FakeClient.seen
    assert seen["url"] == "https://example.ibm/docling" and seen["api_key"] == "k-123"
    o = seen["options"]
    assert [str(f.value) if hasattr(f, "value") else str(f) for f in o.to_formats] == ["json"]
    assert o.image_export_mode.value == "embedded" and o.do_table_structure and o.do_ocr == settings.enable_ocr


def test_missing_credentials_fall_back(tmp_path, monkeypatch):
    """No service URL/key -> clear error inside _parse_docling, parse_file falls back to pypdf instead of crashing."""
    from reportlab.pdfgen import canvas
    pdf = tmp_path / "r.pdf"
    c = canvas.Canvas(str(pdf)); c.drawString(72, 750, "Hello financial world, plain text layer here."); c.save()
    monkeypatch.setattr(settings, "docling_service_url", "")
    monkeypatch.setattr(settings, "docling_service_api_key", "")
    monkeypatch.setattr(settings, "enable_vision", False)
    with pytest.raises(RuntimeError, match="DOCLING_SERVICE_URL"):
        parse_mod._parse_docling(str(pdf), "d")
    res = parse_mod.parse_file(str(pdf), "d")
    assert res.parser == "fallback" and any("Docling service failed" in w for w in res.warnings)
