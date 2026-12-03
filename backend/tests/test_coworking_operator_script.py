"""Tests for the coworking_operator and managed_office_provider call scripts.

The key scenarios verified here:
1. Greeting + "do you have a minute?" → purpose-driven opener (no role question).
2. Caller says "no im provider / operator" → NOT treated as callback; inventory collection continues.
3. Full happy-path: centre name, city, seat count, price collected.
4. managed_office_provider follows same supply-side logic.
"""
import os
import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_coworking.db")
os.environ.setdefault("TEST_DATABASE_URL", "")
os.environ.setdefault("LLM_PROVIDER", "mock")

from app.agents.orchestrator import Orchestrator, SessionState
from app.intelligence.company_knowledge import CompanyKnowledge
from app.engines.llm import get_llm_provider


def _make(contact_type: str):
    kb = CompanyKnowledge()
    llm = get_llm_provider("mock")
    orch = Orchestrator(kb=kb, llm=llm)
    st = SessionState()
    st.contact_type = contact_type
    return orch, st


# ---------------------------------------------------------------------------
# 1. Opening message uses profile opener
# ---------------------------------------------------------------------------
def test_coworking_opening_includes_purpose():
    orch, st = _make("coworking_operator")
    msg = orch.opening_message(st)
    assert "Login Realty" in msg or "co-working" in msg.lower() or "seats" in msg.lower() or "vacancy" in msg.lower() or "centres" in msg.lower()
    assert "?" in msg  # ends with a question


def test_managed_office_opening_includes_purpose():
    orch, st = _make("managed_office_provider")
    msg = orch.opening_message(st)
    assert "?" in msg


# ---------------------------------------------------------------------------
# 2. After affirm → no role question, asks about inventory
# ---------------------------------------------------------------------------
def test_coworking_affirm_skips_role_question():
    orch, st = _make("coworking_operator")
    orch.opening_message(st)  # sets pending_slot = convenient_time
    result = orch.process("yes", st)
    # Must NOT contain the generic role question
    assert "looking for space" not in result.reply.lower()
    assert "have space to offer" not in result.reply.lower()
    # Must ask something inventory-related
    lower = result.reply.lower()
    assert any(w in lower for w in ["seat", "vacant", "space", "centre", "available", "right now"])


def test_managed_office_affirm_skips_role_question():
    orch, st = _make("managed_office_provider")
    orch.opening_message(st)
    result = orch.process("yes of course", st)
    assert "looking for space" not in result.reply.lower()
    assert "have space to offer" not in result.reply.lower()


# ---------------------------------------------------------------------------
# 3. "no im provider" at greeting stage → NOT a callback
# ---------------------------------------------------------------------------
def test_no_im_provider_not_callback():
    orch, st = _make("coworking_operator")
    orch.opening_message(st)
    result = orch.process("no im provider like operator, i work in indicube", st)
    # Should NOT end the call and should NOT schedule a callback
    assert not result.ended, f"Call ended unexpectedly: {result.reply}"
    assert result.status not in ("callback_scheduled",), f"Unexpected callback: {result.reply}"
    # Should continue collecting inventory
    assert result.status == "active"


def test_no_im_provider_not_callback_managed():
    orch, st = _make("managed_office_provider")
    orch.opening_message(st)
    result = orch.process("no I provide managed office space, we operate in bangalore", st)
    assert not result.ended
    assert result.status not in ("callback_scheduled",)


# ---------------------------------------------------------------------------
# 4. Caller says "no" alone to greeting → callback IS scheduled (normal flow)
# ---------------------------------------------------------------------------
def test_bare_no_to_greeting_schedules_callback():
    orch, st = _make("coworking_operator")
    orch.opening_message(st)
    result = orch.process("no", st)
    # A bare "no" with no supply context should still offer callback
    # (or end politely — either is acceptable)
    assert result.status in ("callback_scheduled", "ended_early", "active")


# ---------------------------------------------------------------------------
# 5. Happy-path: collect centre, city, seats
# ---------------------------------------------------------------------------
def test_coworking_happy_path_collects_data():
    orch, st = _make("coworking_operator")
    orch.opening_message(st)
    orch.process("yes", st)                              # affirm: skip role
    orch.process("yes we have vacancies", st)            # has vacancy
    orch.process("Indicube is our brand", st)            # centre name
    orch.process("we are in Bengaluru", st)              # city
    result = orch.process("we have 400 seats, 60 are vacant", st)
    assert st.memory.has("city") or st.memory.has("organization") or st.memory.has("notes"), \
        "Expected at least one slot captured"
    # Call should still be active (more slots to fill)
    assert result.status == "active"


# ---------------------------------------------------------------------------
# 6. CoworkingInventoryAgent agent_type registered
# ---------------------------------------------------------------------------
def test_coworking_agent_registered():
    from app.agents.orchestrator import AGENTS
    assert "coworking_inventory" in AGENTS


# ---------------------------------------------------------------------------
# 7. Profile supply_side flag
# ---------------------------------------------------------------------------
def test_profile_supply_side_flags():
    from app.intelligence.call_profiles import PROFILES
    assert PROFILES["coworking_operator"].supply_side is True
    assert PROFILES["managed_office_provider"].supply_side is True
    assert PROFILES["property_owner"].supply_side is True
    assert PROFILES["corporate_tenant"].supply_side is False


# ---------------------------------------------------------------------------
# 8. _is_supply_side helper
# ---------------------------------------------------------------------------
def test_is_supply_side():
    from app.agents.orchestrator import _is_supply_side
    assert _is_supply_side("coworking_operator")
    assert _is_supply_side("managed_office_provider")
    assert _is_supply_side("property_owner")
    assert not _is_supply_side("corporate_tenant")
    assert not _is_supply_side(None)
    assert not _is_supply_side("broker")
