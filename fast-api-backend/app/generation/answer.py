"""Stage 7: context-aware answer generation (optional SQL / calculator / figure tools) + citations.
Implemented as an event generator so the same logic powers /chat/ask and /chat/ask/stream."""
from typing import Iterator
from .. import llm
from ..config import settings
from ..db.models import Element
from ..db.session import SessionLocal
from ..retrieval.expand import build_context, citations
from ..retrieval.hybrid import dedupe, rerank, retrieve
from ..retrieval.understand import understand
from ..structured import store
from .tools_calc import evaluate
from .verify import grounding_check, NOT_FOUND

TOOLS = [
    {"type": "function", "function": {
        "name": "sql_query",
        "description": "Run a read-only DuckDB SELECT on the financial tables listed under AVAILABLE TABLES. "
                       "Use for exact lookups, filters, sums and aggregates. Quote table names.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate arithmetic exactly. Supports + - * / ** %, growth(old,new) in percent, "
                       "cagr(begin,end,years), pct(part,whole), avg, sum, min, max, round.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "inspect_figure",
        "description": "Look at a chart/figure image again to answer a specific visual question. Use the figure_id from CONTEXT.",
        "parameters": {"type": "object", "properties": {"figure_id": {"type": "string"}, "question": {"type": "string"}},
                       "required": ["figure_id", "question"]}}},
]

SYSTEM = (
    "You are a precise financial document analyst.\n"
    "Rules:\n"
    "1. Answer ONLY from CONTEXT and tool results. If they do not contain the answer, reply exactly: "
    f"'{NOT_FOUND}'\n"
    "2. Cite every factual claim as [file, p.N].\n"
    "3. NEVER do arithmetic yourself. Use `calculate` for any sum, difference, growth rate, margin or ratio, "
    "and `sql_query` for exact values or aggregates from tables.\n"
    "4. Always state units and currency (e.g. 'INR crore') and the reporting period with numbers.\n"
    "5. Be concise. Use a short table only when comparing several values."
)


SYSTEM_PLAIN = (
    "You are a precise financial document analyst.\n"
    "Rules:\n"
    "1. Answer ONLY from CONTEXT. If it does not contain the answer, reply exactly: "
    f"'{NOT_FOUND}'\n"
    "2. Cite every factual claim as [file, p.N].\n"
    "3. When you compute anything (sum, growth, margin, ratio), show the numbers you used and the formula.\n"
    "4. Always state units and currency (e.g. 'INR crore') and the reporting period with numbers.\n"
    "5. Be concise. Use a short table only when comparing several values."
)


def _run_tool(name: str, args: dict, doc_ids: list[str], trace: list[dict]) -> dict:
    if name == "sql_query":
        result = store.run_select(args["sql"], doc_ids)
    elif name == "calculate":
        result = {"result": evaluate(args["expression"])}
    elif name == "inspect_figure":
        with SessionLocal() as db:
            el = db.get(Element, args["figure_id"])
            if not el or el.doc_id not in doc_ids or not el.asset_path:
                raise ValueError("Unknown figure_id")
            result = {"answer": llm.vision_text(args["question"], el.asset_path)}
    else:
        raise ValueError(f"Unknown tool {name}")
    trace.append({"tool": name, "args": args, "result": str(result)[:500]})
    return result


def answer_events(question: str, doc_ids: list[str], history: list[dict] | None = None) -> Iterator[dict]:
    # 1. understand
    plan = understand(question, history)
    yield {"event": "plan", "data": plan.model_dump()}

    # 2-3. retrieve (per sub-question), fuse, rerank
    queries = plan.sub_questions or [plan.standalone_question]
    pool: list[dict] = []
    for q in queries[:3]:
        pool += retrieve(q, doc_ids, k=8, route=plan.route, fiscal_year=plan.fiscal_year)
    hits = dedupe(rerank(plan.standalone_question, pool))[:8]
    cites = citations(hits)
    yield {"event": "sources", "data": cites}

    if not hits and not store.list_tables(doc_ids):
        yield {"event": "answer", "data": {"answer": NOT_FOUND, "grounded": True, "citations": [],
                                           "plan": plan.model_dump(), "toolCalls": []}}
        return

    # 4. expand -> context
    context = build_context(hits)
    tables = store.describe_tables(doc_ids)

    # 5. generate (with SQL/calculator/figure tools, or plain retrieve-then-answer when ENABLE_TOOLS=false)
    trace: list[dict] = []
    if settings.enable_tools:
        user = (f"QUESTION: {plan.standalone_question}\n\nAVAILABLE TABLES:\n{tables}\n\nCONTEXT:\n{context}")
        answer = llm.chat_tools(SYSTEM, user, TOOLS, lambda n, a: _run_tool(n, a, doc_ids, trace))
    else:
        answer = llm.chat(SYSTEM_PLAIN, f"QUESTION: {plan.standalone_question}\n\nCONTEXT:\n{context}")

    # 6. verify
    grounded, unsupported = True, []
    if settings.enable_grounding_check:
        v = grounding_check(answer, context, trace)
        answer, grounded, unsupported = v["answer"], v["grounded"], v["unsupported"]

    yield {"event": "answer", "data": {
        "answer": answer, "grounded": grounded, "unsupportedClaims": unsupported,
        "citations": cites, "plan": plan.model_dump(), "toolCalls": trace}}


def answer_question(question: str, doc_ids: list[str], history: list[dict] | None = None) -> dict:
    final = {}
    for ev in answer_events(question, doc_ids, history):
        if ev["event"] == "answer":
            final = ev["data"]
    return final
