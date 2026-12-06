import json
import time
from fastapi.testclient import TestClient
from app.main import app

CSV = b"segment,revenue,profit\nRetail,500,50\nCloud,300,90\nServices,200,20\n"


def test_full_flow():
    with TestClient(app) as c:
        assert c.get("/health").json() == {"ok": True}

        r = c.post("/documents/upload", files={"file": ("bad.exe", b"x")})
        assert r.status_code == 400

        r = c.post("/documents/upload", files={"file": ("sales.csv", CSV, "text/csv")})
        assert r.status_code == 200
        doc_id = r.json()["documentId"]

        st = c.get(f"/documents/{doc_id}/status").json()      # background task already ran
        assert st["status"] == "ready", st
        assert st["meta"]["company"] == "Acme Ltd" and st["meta"]["fiscal_year"] == 2024 and st["chunks"] >= 1

        els = c.get(f"/documents/{doc_id}/elements", params={"type": "table"}).json()
        assert len(els) == 1 and els[0]["columns"][1]["name"] == "revenue"
        rows = c.get(f"/documents/{doc_id}/tables/{els[0]['id']}").json()
        assert len(rows["rows"]) == 3 and rows["units"] == "crore"

        tabs = c.get("/data/tables", params={"documentIds": doc_id}).json()
        sql = c.post("/data/sql", json={"sql": f'SELECT SUM(revenue) FROM "{tabs[0]["table"]}"', "documentIds": [doc_id]})
        assert sql.json()["rows"][0][0] == 1000
        assert c.post("/data/sql", json={"sql": "DROP TABLE x", "documentIds": [doc_id]}).status_code == 400

        s = c.post("/search", json={"query": "revenue by segment", "documentIds": [doc_id], "route": "table"}).json()
        assert s["hits"] and s["hits"][0]["type"] == "table"
        # isolation: another doc id returns nothing
        assert c.post("/search", json={"query": "revenue", "documentIds": ["nope"]}).json()["hits"] == []

        a = c.post("/chat/ask", json={"question": "What is total revenue?", "documentIds": [doc_id]}).json()
        assert "1000" in a["answer"] and a["grounded"] is True
        assert [t["tool"] for t in a["toolCalls"]] == ["sql_query", "calculate"]
        assert a["plan"]["route"] == "table" and a["citations"]

        with c.stream("POST", "/chat/ask/stream", json={"question": "revenue?", "documentIds": [doc_id]}) as resp:
            body = "".join(resp.iter_text())
        assert "event: plan" in body and "event: sources" in body and "event: answer" in body and "event: done" in body

        assert c.post("/simulation/message", json={"message": "x"}).status_code == 404   # agents/board removed
        assert c.post("/board/compose", json={"documentIds": [doc_id]}).status_code == 404

        # plain hybrid RAG mode: no tool calls, one answer from the retrieved context
        from app.config import settings
        settings.enable_tools = False
        try:
            p = c.post("/chat/ask", json={"question": "What is total revenue?", "documentIds": [doc_id]}).json()
        finally:
            settings.enable_tools = True
        assert p["toolCalls"] == [] and p["answer"] == "stub reply" and p["citations"]

        assert c.delete(f"/documents/{doc_id}").status_code == 200
        assert c.get(f"/documents/{doc_id}/status").status_code == 404
        assert c.post("/search", json={"query": "revenue", "documentIds": [doc_id]}).json()["hits"] == []
        assert c.get("/data/tables", params={"documentIds": doc_id}).json() == []
