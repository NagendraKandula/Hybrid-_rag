import hashlib
import os
import tempfile
import numpy as np
import pytest

_tmp = tempfile.mkdtemp()
os.environ.update({
    "DATABASE_URL": f"sqlite:///{_tmp}/t.db", "QDRANT_URL": ":memory:", "DUCKDB_PATH": f"{_tmp}/t.duckdb",
    "UPLOAD_DIR": f"{_tmp}/up", "ASSETS_DIR": f"{_tmp}/assets", "EMBED_DIM": "8",
    "ENABLE_RERANK": "false", "ENABLE_VISION": "false", "GEMINI_API_KEY": "test",
})


def _h(tok: str) -> int:
    return int(hashlib.md5(tok.encode()).hexdigest(), 16)


class _Sp:
    def __init__(self, text):
        toks = [t for t in text.lower().split() if t]
        ids = sorted({_h(t) % 10000 for t in toks})
        self.indices = np.array(ids, dtype=np.int64)
        self.values = np.ones(len(ids), dtype=np.float32)


@pytest.fixture(scope="session", autouse=True)
def fake_models():
    from app import llm
    from app.ingest import index
    from app.retrieval import hybrid

    def embed(texts, query=False):
        out = []
        for t in texts:
            v = np.zeros(8)
            for tok in t.lower().split():
                v[_h(tok) % 8] += 1
            n = np.linalg.norm(v) or 1
            out.append((v / n).tolist())
        return out

    def chat_json(system, user):
        if "extract JSON with keys" in system:
            return {"company": "Acme Ltd", "fiscal_period": "FY2024", "currency": "INR", "units": "crore", "status": "audited"}
        if "describe a table" in system or "You describe a table" in system:
            return {"summary": "Revenue and profit by segment for FY2024", "units": "crore", "currency": "INR", "period": "FY2024"}
        if "prepare a question for retrieval" in system:
            q = user.split("Question:")[-1].strip()
            return {"standalone_question": q, "route": "table", "sub_questions": [], "fiscal_year": 2024, "company": None}
        if "fact-checker" in system:
            return {"all_supported": True, "unsupported_claims": [], "revised_answer": ""}
        return {}

    def chat_tools(system, user, tools, run_tool, max_steps=6):
        r = run_tool("sql_query", {"sql": 'SELECT SUM(revenue) AS total FROM "' + _first_table(user) + '"'})
        c = run_tool("calculate", {"expression": "growth(100, 120)"})
        return f"Total revenue is {r['rows'][0][0]} INR crore [sales.csv, p.1]. Growth is {c['result']}%."

    def _first_table(user):
        return user.split('AVAILABLE TABLES:')[1].split('"')[1]

    llm.embed_dense = embed
    llm.chat_json = chat_json
    llm.chat_tools = chat_tools
    llm.chat = lambda system, user, temperature=0.3: "stub reply"
    index.sparse_docs = lambda texts: [_Sp(t) for t in texts]
    index.sparse_query = lambda q: _Sp(q)
    hybrid.sparse_query = index.sparse_query
    yield
