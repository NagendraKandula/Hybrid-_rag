"""Structured financial data: every table becomes a real DuckDB table.
Vectors find WHICH table is relevant; SQL returns the EXACT numbers."""
import re
import threading
import duckdb
import pandas as pd
from ..config import settings

_lock = threading.Lock()
_con: duckdb.DuckDBPyConnection | None = None
DASHES = {"", "-", "—", "–", "n/a", "na", "nil", "NA", "N/A"}

BANNED = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|import|"
    r"call|set|truncate|replace|read_csv|read_parquet|read_json|read_text|glob|"
    r"read_csv_auto|sniff_csv|duckdb_\w+)\b", re.I)


def con() -> duckdb.DuckDBPyConnection:
    global _con
    if _con is None:
        _con = duckdb.connect(settings.duckdb_path)
        _con.execute("""CREATE TABLE IF NOT EXISTS _registry(
            table_name VARCHAR, doc_id VARCHAR, element_id VARCHAR, page INTEGER,
            caption VARCHAR, units VARCHAR, currency VARCHAR, period VARCHAR,
            n_rows INTEGER, columns VARCHAR)""")
        _con.execute("SET enable_external_access=false")   # no file reads/writes from SQL, ever
    return _con


def reset_for_tests() -> None:
    global _con
    _con = None


def _snake(name: str, i: int) -> str:
    s = re.sub(r"\W+", "_", str(name).strip().lower()).strip("_")
    return s or f"col_{i}"


def _coerce_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    vals, bad, good = [], 0, 0
    for x in series:
        if x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() in DASHES:
            vals.append(None)
            continue
        t = str(x).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = re.sub(r"(?i)rs\.?|inr|usd|[()₹$€£,%\s]", "", t)
        try:
            v = float(t)
            vals.append(-v if neg else v)
            good += 1
        except ValueError:
            vals.append(None)
            bad += 1
    if good and bad / (good + bad) <= 0.2:
        return pd.Series(vals, index=series.index, dtype="float64")
    return series.astype(str)


def clean_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    originals = [str(c) for c in df.columns]
    names, seen = [], {}
    for i, c in enumerate(originals):
        n = _snake(c, i)
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    df.columns = names
    for c in df.columns:
        df[c] = _coerce_numeric(df[c])
    return df, [{"name": n, "original": o} for n, o in zip(names, originals)]


def register_table(doc_id: str, idx: int, element_id: str, df: pd.DataFrame, page: int,
                   caption: str, units: str, currency: str, period: str) -> tuple[str, list[dict]]:
    df, cols = clean_df(df)
    slug = re.sub(r"\W+", "_", (caption or "table").lower()).strip("_")[:20]
    name = f"t_{doc_id[:8]}_{idx}_{slug}".rstrip("_")
    with _lock:
        c = con()
        c.register("tmp_df", df)
        c.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM tmp_df')
        c.unregister("tmp_df")
        c.execute("INSERT INTO _registry VALUES (?,?,?,?,?,?,?,?,?,?)",
                  [name, doc_id, element_id, page, caption, units, currency, period,
                   len(df), ", ".join(x["name"] for x in cols)])
    return name, cols


def delete_doc_tables(doc_id: str) -> None:
    with _lock:
        c = con()
        for (t,) in c.execute("SELECT table_name FROM _registry WHERE doc_id=?", [doc_id]).fetchall():
            c.execute(f'DROP TABLE IF EXISTS "{t}"')
        c.execute("DELETE FROM _registry WHERE doc_id=?", [doc_id])


def list_tables(doc_ids: list[str]) -> list[dict]:
    if not doc_ids:
        return []
    q = ",".join("?" * len(doc_ids))
    with _lock:
        rows = con().execute(
            f"SELECT table_name, doc_id, element_id, page, caption, units, currency, period, n_rows, columns "
            f"FROM _registry WHERE doc_id IN ({q}) ORDER BY doc_id, page", doc_ids).fetchall()
    keys = ["table", "doc_id", "element_id", "page", "caption", "units", "currency", "period", "rows", "columns"]
    return [dict(zip(keys, r)) for r in rows]


def describe_tables(doc_ids: list[str], limit: int = 25) -> str:
    lines = []
    for t in list_tables(doc_ids)[:limit]:
        lines.append(f'- "{t["table"]}" (p.{t["page"]}, units: {t["units"] or "?"} {t["currency"] or ""}, '
                     f'period: {t["period"] or "?"}, {t["rows"]} rows) {t["caption"][:120]}\n'
                     f'  columns: {t["columns"]}')
    return "\n".join(lines) or "(no tables)"


def get_table_rows(table: str, limit: int = 200) -> dict:
    with _lock:
        cur = con().execute(f'SELECT * FROM "{table}" LIMIT {int(limit)}')
        cols = [d[0] for d in cur.description]
        return {"columns": cols, "rows": cur.fetchall()}


def validate_sql(sql: str, doc_ids: list[str]) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s or "--" in s or "/*" in s:
        raise ValueError("Only a single statement without comments is allowed.")
    if not re.match(r"(?is)^(select|with)\b", s):
        raise ValueError("Only SELECT queries are allowed.")
    if BANNED.search(s):
        raise ValueError("Query contains a forbidden keyword.")
    allowed = {t["table"] for t in list_tables(doc_ids)}
    ctes = set(re.findall(r"(?i)\b(\w+)\s+as\s*\(", s))
    for ref in re.findall(r'(?i)\b(?:from|join)\s+("?\w+"?)', s):
        ref = ref.strip('"')
        if ref not in allowed and ref not in ctes:
            raise ValueError(f"Table '{ref}' is not available. Allowed: {sorted(allowed)}")
    return s


def run_select(sql: str, doc_ids: list[str]) -> dict:
    s = validate_sql(sql, doc_ids)
    with _lock:
        cur = con().execute(f"SELECT * FROM ({s}) AS q LIMIT {settings.max_sql_rows}")
        cols = [d[0] for d in cur.description]
        return {"columns": cols, "rows": cur.fetchall()}
