"""Turns a DocProfile into a dynamic board: standard seats + custom domain seats."""
from .. import llm
from ..schemas import AgentSpec, DocProfile

ROSTER = ["CTO", "CMO", "CFO", "CPO", "COO", "CSO", "Legal"]


def compose_board(profile: DocProfile) -> list[AgentSpec]:
    data = llm.chat_json(
        f"Assemble an advisory board of 4-6 seats. Start from this roster: {ROSTER}. "
        "Add custom seats ONLY when the business needs domain expertise (e.g. Healthcare Compliance). "
        'Return {"agents":[{"id","title","focus","persona"}]}. '
        "id must be short with no spaces. Each persona is a 2-sentence system prompt that references "
        "specifics from the profile.",
        profile.model_dump_json(),
    )
    return [AgentSpec(**a) for a in data.get("agents", [])]
