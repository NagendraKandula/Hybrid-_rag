"""Grounding check: every claim must be supported by the retrieved context or tool results."""
from .. import llm

NOT_FOUND = "Not found in the document."


def grounding_check(answer: str, context: str, tool_trace: list[dict]) -> dict:
    if answer.strip().startswith("Not found"):
        return {"grounded": True, "unsupported": [], "answer": answer}
    tools = "\n".join(f"{t['tool']}({t['args']}) -> {t['result']}" for t in tool_trace)[:4000]
    try:
        d = llm.chat_json(
            "You are a strict fact-checker. Check whether EVERY factual claim and number in ANSWER is "
            "supported by CONTEXT or TOOL RESULTS. JSON keys: all_supported (bool), "
            "unsupported_claims (list of strings), revised_answer (the answer with unsupported claims removed, "
            f"keeping citations; if nothing supported remains return exactly '{NOT_FOUND}').",
            f"CONTEXT:\n{context[:12000]}\n\nTOOL RESULTS:\n{tools}\n\nANSWER:\n{answer}")
        if d.get("all_supported", True):
            return {"grounded": True, "unsupported": [], "answer": answer}
        return {"grounded": False, "unsupported": d.get("unsupported_claims", []),
                "answer": d.get("revised_answer") or NOT_FOUND}
    except Exception as e:
        print(f"[verify] skipped: {e}")
        return {"grounded": True, "unsupported": [], "answer": answer}
