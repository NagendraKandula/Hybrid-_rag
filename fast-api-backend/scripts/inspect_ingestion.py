#!/usr/bin/env python
"""Run the ingestion stages ONE BY ONE on a single document and check each stage.

  python scripts/inspect_ingestion.py samples/sample_financial_report.pdf --mock
  python scripts/inspect_ingestion.py samples/sample_financial_report.pdf              # real LLM + embeddings
  python scripts/inspect_ingestion.py my.pdf --stage chunk                            # stop after a stage
  python scripts/inspect_ingestion.py my.pdf --memory                                 # real LLM, in-memory Qdrant

--mock    no API calls: stubbed LLM / embeddings / BM25, in-memory Qdrant. Free, offline. Checks structure only.
          (enrich values are fake and marked [MOCK], so judge enrichment quality only in a real run)
--memory  use in-memory Qdrant instead of your real instance (real run otherwise writes a temporary
          collection `ingest_test_xxxx` to the Qdrant in .env and deletes it at the end)

Outputs go to ingestion_report/<file>/: report.md, report.json, elements.json, chunks.json, tables/*.csv, assets/
Exit code 1 if any check FAILs.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = ["parse", "enrich", "structure", "chunk", "index"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file")
ap.add_argument("--stage", choices=STAGES + ["all"], default="all", help="run up to and including this stage")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--memory", action="store_true")
ap.add_argument("--keep", action="store_true", help="keep the temporary Qdrant collection")
ap.add_argument("--no-pipeline", action="store_true", help="skip the final end-to-end run_ingestion() wiring check")
ap.add_argument("--out", default=None)
args = ap.parse_args()

SRC = Path(args.file).resolve()
if not SRC.exists():
    sys.exit(f"File not found: {SRC}")

OUT = Path(args.out) if args.out else ROOT / "ingestion_report" / SRC.stem
if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "tables").mkdir(parents=True)
TMP = Path(tempfile.mkdtemp())

# Isolate everything this script touches BEFORE importing the app.
os.environ.update({
    "DUCKDB_PATH": str(TMP / "test.duckdb"), "ASSETS_DIR": str(OUT / "assets"),
    "DATABASE_URL": f"sqlite:///{TMP}/test.db", "UPLOAD_DIR": str(TMP / "uploads"),
})
if args.mock or args.memory:
    os.environ["QDRANT_URL"] = ":memory:"
if args.mock:
    os.environ.update({"EMBED_DIM": "256", "ENABLE_RERANK": "false", "ENABLE_VISION": "true",
                       "OPENAI_API_KEY": "mock", "GEMINI_API_KEY": "mock"})

import numpy as np  # noqa: E402
from qdrant_client import models  # noqa: E402

from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.ingest import index as index_mod  # noqa: E402
from app.ingest.chunk import CHILD_WORDS, build_chunks  # noqa: E402
from app.ingest.enrich import enrich_figures, enrich_tables, extract_doc_meta  # noqa: E402
from app.ingest.parse import ParseResult, parse_file  # noqa: E402
from app.retrieval import hybrid  # noqa: E402
from app.structured import store  # noqa: E402

DOC_ID = uuid.uuid4().hex
TEST_COLLECTION = f"ingest_test_{DOC_ID[:8]}"
settings.qdrant_collection = TEST_COLLECTION

RESULTS: list[tuple[str, str, str]] = []
LOG: list[str] = []


def say(msg=""):
    print(msg)
    LOG.append(msg)


def head(title):
    say("\n" + "=" * 78)
    say(title)
    say("=" * 78)


def check(level, stage, msg):
    RESULTS.append((level, stage, msg))
    say(f"  [{level}] {msg}")


def short(text, n=110):
    t = " ".join(str(text).split())
    return t if len(t) <= n else t[: n - 1] + "…"


# ───────────────────────────── mock models ─────────────────────────────
def install_mocks():
    def h(tok):
        return int(hashlib.md5(tok.encode()).hexdigest(), 16)

    dim = settings.embed_dim

    def embed(texts, *a, **k):
        out = []
        for t in texts:
            v = np.zeros(dim)
            toks = re.findall(r"\w+", t.lower())
            for tok in toks:
                v[h(tok) % dim] += 1
            out.append((v / (np.linalg.norm(v) or 1)).tolist())
        return out

    class Sp:
        def __init__(self, text):
            ids = sorted({h(t) % 50000 for t in re.findall(r"\w+", text.lower())})
            self.indices = np.array(ids, dtype=np.int64)
            self.values = np.ones(len(ids), dtype=np.float32)

    def detect(text):
        yr = re.search(r"FY\s?(20\d{2}|\d{2})", text)
        cur = "INR" if re.search(r"INR|₹|Rs\.?", text) else ("USD" if re.search(r"\$|USD", text) else "")
        unit = re.search(r"crore|lakh|million|thousand", text, re.I)
        return (f"FY{yr.group(1)}" if yr else ""), cur, (unit.group(0).lower() if unit else "")

    def chat_json(system, user):
        period, cur, unit = detect(user)
        if "extract JSON with keys" in system:
            low = user.lower()
            st = "audited" if "audited" in low and "unaudited" not in low else "unknown"
            return {"company": "MockCo", "fiscal_period": period, "currency": cur, "units": unit, "status": st}
        if "You describe a table" in system:
            return {"summary": "[MOCK] " + short(user.split("\n\n", 1)[-1], 300), "units": unit,
                    "currency": cur, "period": period}
        return {}

    def vision_json(prompt, path):
        return {"kind": "bar_chart", "informative": True, "title": "[MOCK] chart", "description": "[MOCK] a bar chart",
                "units": "", "series": [], "key_takeaway": "[MOCK] takeaway"}

    llm.embed_dense = embed
    llm.chat_json = chat_json
    llm.vision_json = vision_json
    llm.vision_text = lambda prompt, path: ""
    index_mod.sparse_docs = lambda texts: [Sp(t) for t in texts]
    index_mod.sparse_query = lambda q: Sp(q)
    hybrid.sparse_query = index_mod.sparse_query


if args.mock:
    install_mocks()

# ───────────────────────────── stages ─────────────────────────────


def stage_parse():
    head("STAGE 1-2  PARSE  (layout, tables, figures, OCR)")
    t0 = time.time()
    try:
        res = parse_file(str(SRC), DOC_ID)
    except Exception as e:
        check("FAIL", "parse", f"Parser crashed: {type(e).__name__}: {e}")
        return ParseResult([], 0)
    els = res.elements
    say(f"parser={res.parser}  pages={res.pages}  elements={len(els)}  ocr_used={res.ocr_used}  ({time.time() - t0:.1f}s)")
    for w in res.warnings:
        check("WARN", "parse", w)

    by_type = {t: [e for e in els if e.type == t] for t in ("text", "table", "figure")}
    say(f"  text={len(by_type['text'])}  tables={len(by_type['table'])}  figures={len(by_type['figure'])}")

    if not els:
        check("FAIL", "parse", "No elements extracted")
        return res
    check("PASS", "parse", f"{len(els)} elements extracted")

    chars = {p: 0 for p in range(1, res.pages + 1)}
    for e in by_type["text"]:
        chars[e.page] = chars.get(e.page, 0) + len(e.text)
    empty = [p for p, c in chars.items() if c < 100]
    if res.parser != "sheet":
        if empty:
            check("WARN", "parse", f"Pages with almost no text (scanned? OCR off?): {empty}")
        else:
            check("PASS", "parse", f"Every page has text ({min(chars.values())}-{max(chars.values())} chars/page)")

    heads = []
    for e in by_type["text"] + by_type["table"] + by_type["figure"]:
        if e.section and e.section not in heads:
            heads.append(e.section)
    if res.parser == "sheet":
        pass
    elif heads:
        check("PASS", "parse", f"{len(heads)} section headings detected")
        for hd in heads[:12]:
            say(f"      - {hd}")
    else:
        check("WARN", "parse", "No section headings detected, chunk headers will be weak (normal for the fallback parser)")

    if not by_type["table"]:
        check("WARN", "parse", "No tables detected. If the document has tables, the parser missed them")
    for i, t in enumerate(by_type["table"], 1):
        shape = t.df.shape if t.df is not None else None
        say(f"\n  TABLE {i}  page={t.page}  section='{t.section}'  shape={shape}  caption='{short(t.caption, 60)}'")
        for line in t.text.splitlines()[:7]:
            say("      " + line[:110])
        if t.df is None or t.df.empty or t.df.shape[1] < 2:
            check("WARN", "parse", f"Table {i} (p.{t.page}) has no usable dataframe")
        else:
            t.df.to_csv(OUT / "tables" / f"table_{i}_p{t.page}.csv", index=False)
    if by_type["table"]:
        check("PASS", "parse", f"{len(by_type['table'])} table(s) saved to tables/*.csv for you to open and compare with the source")

    for i, f in enumerate(by_type["figure"], 1):
        size = "?"
        try:
            from PIL import Image
            size = "x".join(map(str, Image.open(f.image_path).size))
        except Exception:
            pass
        say(f"  FIGURE {i}  page={f.page}  image={Path(f.image_path).name}  size={size}  caption='{short(f.caption, 60)}'")
    if by_type["figure"]:
        check("PASS", "parse", f"{len(by_type['figure'])} figure image(s) saved to assets/")
    elif res.parser != "sheet":
        check("WARN", "parse", "No figures extracted (expected for fallback parser, or the file has no images)")

    say("\n  First text elements:")
    for e in by_type["text"][:4]:
        say(f"    p.{e.page} [{e.section or '-'}] {short(e.text)}")

    dump = [{"type": e.type, "page": e.page, "section": e.section, "caption": e.caption,
             "text": e.text[:1500], "image": e.image_path,
             "df_shape": list(e.df.shape) if e.df is not None else None} for e in els]
    (OUT / "elements.json").write_text(json.dumps(dump, indent=1, ensure_ascii=False))
    return res


def stage_enrich(res):
    head("STAGE 2b  ENRICH  (document metadata, table summaries, chart understanding)")
    if args.mock:
        say("  (mock mode: values below are fake, judge enrichment quality in a real run)")
    meta = extract_doc_meta(res.elements, SRC.name)
    say(f"  doc meta: {json.dumps(meta, ensure_ascii=False)}")
    for k in ("company", "fiscal_period", "currency", "units"):
        if meta.get(k):
            check("PASS", "enrich", f"doc {k} = '{meta[k]}'")
        else:
            check("WARN", "enrich", f"doc {k} is empty (is it stated in the first ~3500 chars of text?)")
    if meta.get("fiscal_year"):
        check("PASS", "enrich", f"fiscal_year parsed = {meta['fiscal_year']} (used as a search filter)")
    else:
        check("WARN", "enrich", "fiscal_year not found, year filtering will not work for this document")
    if meta.get("status") in ("audited", "unaudited", "projection"):
        say(f"  status = {meta['status']}")

    enrich_tables(res.elements, meta)
    for i, t in enumerate([e for e in res.elements if e.type == "table"], 1):
        say(f"\n  TABLE {i} p.{t.page}: units='{t.meta.get('units')}' currency='{t.meta.get('currency')}' "
            f"period='{t.meta.get('period')}'\n      summary: {short(t.summary, 200)}")
        if not t.summary.strip():
            check("FAIL", "enrich", f"Table {i} has an empty summary (nothing to embed)")
        elif not t.meta.get("units") and not t.meta.get("currency"):
            check("WARN", "enrich", f"Table {i} (p.{t.page}) has no units/currency, financial answers may lack units")
    n_tab = len([e for e in res.elements if e.type == "table"])
    if n_tab and all(e.summary.strip() for e in res.elements if e.type == "table"):
        check("PASS", "enrich", f"all {n_tab} table(s) have a summary")

    before = len([e for e in res.elements if e.type == "figure"])
    res.elements = enrich_figures(res.elements)
    figs = [e for e in res.elements if e.type == "figure"]
    if before:
        say(f"\n  figures: {before} found -> {len(figs)} kept, {before - len(figs)} dropped (logo/decorative/no vision)")
        for f in figs:
            say(f"    p.{f.page} kind={f.meta.get('kind')} :: {short(f.summary, 160)}")
        if figs:
            check("PASS", "enrich", f"{len(figs)} informative figure(s) described")
        else:
            check("WARN", "enrich", "All figures dropped. Is ENABLE_VISION=true and did the vision model answer?")
    return meta


def stage_structure(res):
    head("STAGE 4a  STRUCTURE  (tables -> DuckDB, numbers converted)")
    tables = [e for e in res.elements if e.type == "table" and e.df is not None and not e.df.empty]
    if not tables:
        say("  no tables to register")
        return
    for i, el in enumerate(tables):
        name, cols = store.register_table(DOC_ID, i, el.id, el.df, el.page, el.caption or el.section,
                                          el.meta.get("units", ""), el.meta.get("currency", ""), el.meta.get("period", ""))
        el.meta.update({"duckdb_table": name, "columns": cols, "rows": len(el.df)})
        with store._lock:
            desc = store.con().execute(f'DESCRIBE "{name}"').fetchall()
            sample = store.con().execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()
        numeric = [d[0] for d in desc if re.match(r"(DOUBLE|BIGINT|INTEGER|DECIMAL|FLOAT|HUGEINT)", d[1])]
        say(f"\n  {name}  rows={len(el.df)}")
        say("      columns: " + ", ".join(f"{d[0]}:{d[1]}" for d in desc))
        say(f"      sample : {sample}")
        if numeric:
            check("PASS", "structure", f"{name}: {len(numeric)} numeric column(s) {numeric}")
        else:
            check("WARN", "structure", f"{name}: no numeric columns. Were numbers read as text? SUM() will not work")
    n = len(store.list_tables([DOC_ID]))
    (check("PASS", "structure", f"{n} table(s) registered and listed in DuckDB") if n == len(tables)
     else check("FAIL", "structure", f"registered {n} of {len(tables)} tables"))


def stage_chunk(res, meta):
    head("STAGE 3  CHUNK  (text parent-child, tables whole, figures as one chunk)")
    chunks = build_chunks(SRC.name, res.elements, meta)
    by = {t: [c for c in chunks if c.type == t] for t in ("text", "table", "figure")}
    say(f"  chunks={len(chunks)}  text={len(by['text'])}  table={len(by['table'])}  figure={len(by['figure'])}")
    if not chunks:
        check("FAIL", "chunk", "No chunks produced")
        return chunks
    check("PASS", "chunk", f"{len(chunks)} chunks produced")

    n_tab = len([e for e in res.elements if e.type == "table"])
    n_fig = len([e for e in res.elements if e.type == "figure"])
    (check("PASS", "chunk", f"tables are whole: {len(by['table'])} table chunk(s) for {n_tab} table(s), none split")
     if len(by["table"]) == n_tab else check("FAIL", "chunk", f"{len(by['table'])} table chunks for {n_tab} tables"))
    if len(by["figure"]) != n_fig:
        check("FAIL", "chunk", f"{len(by['figure'])} figure chunks for {n_fig} figures")

    if by["text"]:
        wc = [len(c.text.split()) for c in by["text"]]
        say(f"  text child words: min={min(wc)} avg={sum(wc) // len(wc)} max={max(wc)} (target <= {CHILD_WORDS})")
        pw = [len(c.parent_text.split()) for c in by["text"]]
        say(f"  parent words    : min={min(pw)} avg={sum(pw) // len(pw)} max={max(pw)}")
        (check("PASS", "chunk", "all text children within size limit") if max(wc) <= CHILD_WORDS
         else check("FAIL", "chunk", f"a text chunk has {max(wc)} words"))
        tiny = [c for c in by["text"] if len(c.text.split()) < 15]
        if tiny:
            check("WARN", "chunk", f"{len(tiny)} very short text chunk(s) (<15 words), usually section tails")

    empty = [c for c in chunks if not c.embed_text.strip()]
    (check("FAIL", "chunk", f"{len(empty)} chunk(s) have empty embed text") if empty
     else check("PASS", "chunk", "no empty chunks"))
    bad_pages = [c for c in chunks if not (1 <= c.page <= max(res.pages, 1))]
    (check("FAIL", "chunk", f"{len(bad_pages)} chunk(s) have a page outside 1..{res.pages}") if bad_pages
     else check("PASS", "chunk", f"all chunk page numbers valid (citations will be right)"))
    dup = len(chunks) - len({c.embed_text for c in chunks})
    (check("WARN", "chunk", f"{dup} duplicate chunk(s)") if dup else check("PASS", "chunk", "no duplicate chunks"))
    no_header = [c for c in chunks if SRC.name not in c.embed_text.splitlines()[0]]
    (check("FAIL", "chunk", f"{len(no_header)} chunk(s) are missing the context header")
     if no_header else check("PASS", "chunk", f"context header on every chunk, e.g. '{short(chunks[0].embed_text.splitlines()[0], 80)}'"))
    with_year = sum(1 for c in chunks if c.fiscal_year)
    (check("PASS", "chunk", f"fiscal_year set on {with_year}/{len(chunks)} chunks") if with_year == len(chunks)
     else check("WARN", "chunk", f"fiscal_year missing on {len(chunks) - with_year} chunk(s)"))

    say("\n  Samples:")
    for t in ("text", "table", "figure"):
        if by[t]:
            c = by[t][0]
            say(f"   [{t}] p.{c.page} section='{c.section}'\n       embed: {short(c.embed_text, 170)}"
                f"\n       llm reads: {short(c.parent_text, 170)}")

    (OUT / "chunks.json").write_text(json.dumps(
        [{"type": c.type, "page": c.page, "section": c.section, "fiscal_year": c.fiscal_year, "units": c.units,
          "embed_text": c.embed_text, "parent_text": c.parent_text[:400]} for c in chunks], indent=1, ensure_ascii=False))
    return chunks


def stage_index(chunks):
    head("STAGE 4b-5  INDEX + RETRIEVAL SANITY  (embeddings -> Qdrant, then search our own chunks)")
    qd_target = "in-memory" if settings.qdrant_url == ":memory:" else settings.qdrant_url
    say(f"  Qdrant: {qd_target}   collection: {TEST_COLLECTION}")
    t0 = time.time()
    n = index_mod.index_chunks(DOC_ID, SRC.name, chunks)
    say(f"  upserted {n} points in {time.time() - t0:.1f}s")
    qd = index_mod.get_qdrant()
    flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=DOC_ID))])
    stored = qd.count(TEST_COLLECTION, count_filter=flt, exact=True).count
    (check("PASS", "index", f"Qdrant holds {stored} points = {len(chunks)} chunks")
     if stored == len(chunks) else check("FAIL", "index", f"Qdrant has {stored} points but {len(chunks)} chunks"))

    pts, _ = qd.scroll(TEST_COLLECTION, scroll_filter=flt, limit=1, with_payload=True)
    need = {"doc_id", "filename", "type", "page", "section", "text", "parent_text", "element_id", "fiscal_year"}
    missing = need - set(pts[0].payload) if pts else need
    (check("PASS", "index", "payload has all required fields") if not missing
     else check("FAIL", "index", f"payload missing {sorted(missing)}"))

    # Self-retrieval: query with a phrase taken from the MIDDLE of a chunk; the same page+type must come back.
    # This is a plumbing sanity check, NOT a quality evaluation (use evals/golden_set.jsonl for that).
    tables_f = [c for c in chunks if c.type != "text"][:6]
    texts = [c for c in chunks if c.type == "text"]
    step = max(1, len(texts) // 9)
    sample = tables_f + texts[::step][:9]
    hits_ok, rr = 0, 0.0
    say(f"\n  Self-retrieval on {len(sample)} chunks (query = 14 words from the middle of the chunk, top-5):")
    for c in sample:
        words = c.text.split()
        mid = max(0, len(words) // 2 - 7)
        q = " ".join(words[mid: mid + 14]) or c.text
        got = hybrid.retrieve(q, [DOC_ID], k=5, route="text")
        rank = next((i + 1 for i, h in enumerate(got) if h["page"] == c.page and h["type"] == c.type), None)
        hits_ok += rank is not None
        rr += (1 / rank) if rank else 0
        say(f"    [{'ok ' if rank else 'MISS'}] {c.type:6} p.{c.page}  rank={rank}  q='{short(q, 60)}'")
    rate = hits_ok / max(len(sample), 1)
    msg = f"self-retrieval hit@5 = {hits_ok}/{len(sample)} ({rate:.0%}), MRR = {rr / max(len(sample), 1):.2f}"
    check("PASS" if rate >= 0.85 else ("WARN" if rate >= 0.6 else "FAIL"), "index", msg)

    iso = hybrid.retrieve("revenue", ["some-other-document"], k=5)
    (check("PASS", "index", "document filter isolates results (other doc id returns 0 hits)") if not iso
     else check("FAIL", "index", "LEAK: search with another doc id returned hits"))

    index_mod.delete_document_vectors(DOC_ID)
    left = qd.count(TEST_COLLECTION, count_filter=flt, exact=True).count
    (check("PASS", "index", "delete removed all vectors of the document") if left == 0
     else check("FAIL", "index", f"{left} vectors remain after delete"))
    store.delete_doc_tables(DOC_ID)


def stage_pipeline():
    head("WIRING CHECK  run_ingestion() end to end (what the upload endpoint actually runs)")
    from app.db.models import Document, Element
    from app.db.session import SessionLocal, init_db
    from app.ingest.pipeline import cleanup_document, run_ingestion

    init_db()
    dest = TMP / "uploads" / "x"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC, dest / SRC.name)
    with SessionLocal() as db:
        doc = Document(filename=SRC.name, path=str(dest / SRC.name))
        db.add(doc)
        db.commit()
        doc_id = doc.id
    t0 = time.time()
    run_ingestion(doc_id)
    with SessionLocal() as db:
        d = db.get(Document, doc_id)
        n_el = db.query(Element).filter(Element.doc_id == doc_id).count()
        say(f"  status={d.status} stage={d.stage} pages={d.pages} chunks={d.chunks} elements_saved={n_el} "
            f"tables_in_duckdb={len(store.list_tables([doc_id]))} ({time.time() - t0:.1f}s)")
        say(f"  meta={json.dumps(d.meta, ensure_ascii=False)}")
        if d.status == "ready":
            check("PASS", "pipeline", f"run_ingestion finished: ready, {d.chunks} chunks")
        else:
            check("FAIL", "pipeline", f"run_ingestion ended '{d.status}' at stage '{d.stage}': {d.error}")
        cleanup_document(db, doc_id)


# ───────────────────────────── main ─────────────────────────────
last = len(STAGES) if args.stage == "all" else STAGES.index(args.stage) + 1
say(f"File: {SRC.name}   mode: {'MOCK (no API calls)' if args.mock else 'REAL'}   stages: {STAGES[:last]}")

parsed = stage_parse()
meta = {}
chunks = []
if parsed.elements and last >= 2:
    meta = stage_enrich(parsed)
if parsed.elements and last >= 3:
    stage_structure(parsed)
if parsed.elements and last >= 4:
    chunks = stage_chunk(parsed, meta)
if chunks and last >= 5:
    stage_index(chunks)
if last == len(STAGES) and not args.no_pipeline and parsed.elements:
    stage_pipeline()

if not args.keep and settings.qdrant_url != ":memory:":
    try:
        index_mod.get_qdrant().delete_collection(TEST_COLLECTION)
    except Exception:
        pass

head("SUMMARY")
counts = {k: sum(1 for r in RESULTS if r[0] == k) for k in ("PASS", "WARN", "FAIL")}
say(f"  PASS={counts['PASS']}  WARN={counts['WARN']}  FAIL={counts['FAIL']}")
for lvl in ("FAIL", "WARN"):
    for _, st, msg in [r for r in RESULTS if r[0] == lvl]:
        say(f"  [{lvl}] ({st}) {msg}")
(OUT / "report.md").write_text("```\n" + "\n".join(LOG) + "\n```\n")
(OUT / "report.json").write_text(json.dumps([{"level": a, "stage": b, "message": c} for a, b, c in RESULTS], indent=1))
say(f"\n  Report written to {OUT}")
sys.exit(1 if counts["FAIL"] else 0)
