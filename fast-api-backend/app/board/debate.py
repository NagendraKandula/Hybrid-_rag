"""Board debate. Each agent retrieves its own evidence from the uploaded documents."""
from .. import llm
from ..retrieval.hybrid import retrieve
from ..retrieval.expand import build_context as format_context, citations as sources
from .personas import persona_for

DEFAULT_AGENTS = ["CTO", "CMO", "CFO"]


def agent_turn(agent_id: str, agenda: str, transcript: list[str], onboarding: dict, doc_ids: list[str]) -> dict:
    hits = []
    if doc_ids:
        query = llm.chat(
            "Write ONE short search query (max 15 words) to find facts in a business document "
            "that matter for your role.",
            f"Role: {agent_id}\nTopic: {agenda}",
            temperature=0.0,
        )
        hits = retrieve(query, doc_ids, k=4)

    evidence = format_context(hits) if hits else "No document evidence available."
    system = (
        f"You are the {persona_for(agent_id)}\n"
        "You sit on a startup advisory board. Be concrete and brief (under 80 words). "
        "Use ONLY the document evidence for facts about the business and cite it like [file, p.N]. "
        "If the evidence does not cover something, say so instead of inventing numbers. "
        "Challenge a previous speaker if you disagree."
    )
    user = (
        f"Startup: {onboarding.get('businessName', 'the startup')}\n"
        f"Topic: {agenda}\n\nDebate so far:\n" + "\n".join(transcript[-8:]) +
        f"\n\nDocument evidence:\n{evidence}"
    )
    return {"agent": agent_id, "content": llm.chat(system, user), "sources": sources(hits)}


def run_rounds(agenda: str, onboarding: dict, doc_ids: list[str], n_rounds: int = 2) -> dict:
    agents = onboarding.get("selectedAgents") or DEFAULT_AGENTS
    transcript: list[str] = []
    rounds = []
    for r in range(n_rounds):
        msgs = []
        for a in agents:
            m = agent_turn(a, agenda, transcript, onboarding, doc_ids)
            transcript.append(f"{m['agent']}: {m['content']}")
            msgs.append(m)
        rounds.append({"round": r + 1, "messages": msgs})
    return {"rounds": rounds, "transcript": transcript}
