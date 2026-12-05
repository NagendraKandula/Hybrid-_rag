from .. import llm
from ..schemas import SummaryRequest, SummaryResponse
from ..retrieval.hybrid import retrieve
from ..retrieval.expand import build_context as format_context


def make_summary(req: SummaryRequest) -> SummaryResponse:
    evidence = ""
    if req.documentIds:
        hits = retrieve("key financials, risks, plan, market", req.documentIds, k=5)
        evidence = format_context(hits)[:8000]

    data = llm.chat_json(
        "You are the board supervisor. Write the final decision. JSON keys: "
        'score (string like "7.5/10"), finalSummary (3-4 sentences), strengths (3-5 strings), '
        "concerns (3-5 strings), actionPlan (4-6 concrete, ordered tasks, each starting with a verb). "
        "Ground claims in the transcript and document evidence only.",
        f"Startup: {req.onboardingData.get('businessName', '')}\n\nTranscript:\n"
        + "\n".join(req.transcript) + f"\n\nDocument evidence:\n{evidence}",
    )
    return SummaryResponse(
        score=str(data.get("score", "N/A")),
        finalSummary=data.get("finalSummary", ""),
        strengths=data.get("strengths", []),
        concerns=data.get("concerns", []),
        actionPlan=data.get("actionPlan", []),
    )
