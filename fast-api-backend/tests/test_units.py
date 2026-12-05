import pandas as pd
import pytest
from app.generation.tools_calc import evaluate
from app.ingest.parse import Element, merge_continued_tables
from app.ingest.chunk import build_chunks
from app.structured import store
from app.utils import parse_year


def test_calc():
    assert evaluate("growth(100, 120)") == 20
    assert evaluate("(5+3)*2") == 16
    assert round(evaluate("cagr(100, 121, 2)"), 4) == 10.0
    for bad in ["__import__('os').system('ls')", "open('x')", "2**1000"]:
        with pytest.raises(Exception):
            evaluate(bad)


def test_parse_year():
    assert parse_year("FY24") == 2024 and parse_year("FY2024") == 2024
    assert parse_year("March 31, 2023") == 2023 and parse_year("2023-24") == 2024 and parse_year("none") is None


def test_numeric_coercion_and_sql_guard():
    df = pd.DataFrame({"Segment Name": ["A", "B"], "FY 2024": ["1,200", "(300)"], "Notes": ["x", "y"]})
    name, cols = store.register_table("docunit1", 0, "e1", df, 3, "Seg table", "crore", "INR", "FY2024")
    assert [c["name"] for c in cols] == ["segment_name", "fy_2024", "notes"]
    assert store.run_select(f'SELECT SUM(fy_2024) FROM "{name}"', ["docunit1"])["rows"][0][0] == 900
    for bad in ["DROP TABLE x", "SELECT * FROM read_csv('/etc/passwd')", "SELECT 1; SELECT 2",
                'SELECT * FROM "t_other_table"', "SELECT * FROM _registry"]:
        with pytest.raises(ValueError):
            store.run_select(bad, ["docunit1"])
    assert store.run_select(f'WITH x AS (SELECT * FROM "{name}") SELECT COUNT(*) FROM x', ["docunit1"])["rows"][0][0] == 2
    store.delete_doc_tables("docunit1")
    assert store.list_tables(["docunit1"]) == []


def test_merge_tables_and_chunks():
    d1 = pd.DataFrame({"a": [1], "b": [2]})
    d2 = pd.DataFrame({"a": [3], "b": [4]})
    els = [Element("table", "t1", 1, df=d1), Element("table", "t2", 2, df=d2)]
    merged = merge_continued_tables(els)
    assert len(merged) == 1 and len(merged[0].df) == 2

    long_text = " ".join(f"w{i}" for i in range(600))
    els = [Element("text", long_text, 1, "Risks"), Element("table", "|a|", 2, "Fin", df=d1, summary="sum")]
    chunks = build_chunks("f.pdf", els, {"company": "Acme", "fiscal_year": 2024, "units": "crore", "currency": "INR"})
    types = [c.type for c in chunks]
    assert types.count("table") == 1 and types.count("text") >= 3
    assert all(c.fiscal_year == 2024 for c in chunks)
    assert chunks[0].embed_text.startswith("Acme > f.pdf > Fin")
