from pathlib import Path

from app.agents.orchestrator import Orchestrator, SessionState
from app.intelligence.company_knowledge import CompanyKnowledge

BLANK_KB = Path(__file__).parent / "blank_kb"


def blank_orch() -> Orchestrator:
    """Orchestrator whose company knowledge is completely empty (nothing may be invented)."""
    return Orchestrator(kb=CompanyKnowledge(BLANK_KB))


def converse(texts, agent_type=None, contact_type=None, orch=None, opening=True):
    """Run a scripted conversation; returns (state, [results])."""
    orch = orch or Orchestrator()
    st = SessionState(agent_type=agent_type, contact_type=contact_type)
    if opening:
        orch.opening_message(st)
    return st, [orch.handle(st, t) for t in texts]
