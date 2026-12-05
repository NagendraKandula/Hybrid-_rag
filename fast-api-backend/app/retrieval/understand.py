"""Query understanding: rewrite follow-ups, decompose, route, extract metadata filters."""
from pydantic import BaseModel
from .. import llm


class QueryPlan(BaseModel):
    standalone_question: str
    route: str = "text"                 # text | table | calculation | chart | mixed
    sub_questions: list[str] = []
    fiscal_year: int | None = None
    company: str | None = None


def understand(question: str, history: list[dict] | None = None) -> QueryPlan:
    hist = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in (history or [])[-6:])
    try:
        d = llm.chat_json(
            "You prepare a question for retrieval over financial documents. JSON keys:\n"
            "standalone_question: rewrite so it makes sense without the chat history (resolve 'it', 'that year').\n"
            "route: text (narrative facts) | table (look up values in a statement/table) | "
            "calculation (growth, margin, ratio, totals) | chart (asks about a graph/figure/trend visual) | mixed.\n"
            "sub_questions: [] unless the question has several independent parts; then up to 3 short standalone questions.\n"
            "fiscal_year: integer year if the question names one (FY24 -> 2024), else null.\n"
            "company: company name if named, else null.",
            f"Chat history:\n{hist or '(none)'}\n\nQuestion: {question}")
        plan = QueryPlan(**{k: v for k, v in d.items() if k in QueryPlan.model_fields})
        if not plan.standalone_question:
            plan.standalone_question = question
        if plan.route not in ("text", "table", "calculation", "chart", "mixed"):
            plan.route = "text"
        return plan
    except Exception as e:
        print(f"[understand] fallback: {e}")
        return QueryPlan(standalone_question=question)
