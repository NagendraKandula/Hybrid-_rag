ROLE_PERSONAS = {
    "CTO": "Chief Technology Officer. Cares about architecture, build effort, scalability, technical risk.",
    "CMO": "Chief Marketing Officer. Cares about positioning, channels, CAC, customer acquisition.",
    "CFO": "Chief Financial Officer. Cares about runway, margins, unit economics, funding needs.",
    "CPO": "Chief Product Officer. Cares about user problems, MVP scope, roadmap, retention.",
    "COO": "Chief Operating Officer. Cares about operations, suppliers, logistics, execution.",
    "CSO": "Chief Sales Officer. Cares about pipeline, pricing, sales cycle, partnerships.",
    "Legal": "Legal & Compliance counsel. Cares about regulation, contracts, IP, data protection.",
}


def persona_for(agent_id: str) -> str:
    return ROLE_PERSONAS.get(agent_id, f"{agent_id}, a domain expert advising a startup board.")
