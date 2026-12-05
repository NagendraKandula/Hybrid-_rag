from .. import llm
from ..schemas import ExecuteRequest
from ..retrieval.hybrid import retrieve
from ..retrieval.expand import build_context as format_context, citations as sources


def execute_task(req: ExecuteRequest) -> dict:
    hits = retrieve(req.task, req.documentIds, k=5) if req.documentIds else []
    data = llm.chat_json(
        "You are the best-suited executive for this task. JSON keys: agent (role, e.g. CFO), "
        "status ('completed'), thoughtProcess (2-3 sentences), deliverableTitle, "
        "deliverableContent (an object of section name -> text or list of strings). "
        "Use document evidence for facts and mark assumptions clearly.",
        f"Task: {req.task}\nStartup context: {req.startupContext}\n\n"
        f"Document evidence:\n{format_context(hits)[:8000] if hits else 'None'}",
    )
    data["sources"] = sources(hits)
    return data
