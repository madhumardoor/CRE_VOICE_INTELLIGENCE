"""The script changes with the kind of person being called (the "Who are you calling?" filter)."""
import re
from pathlib import Path

import pytest

from app.agents.llm_orchestrator import LLMOrchestrator
from app.agents.orchestrator import AGENTS, CONTACT_TYPE_AGENT, SessionState
from app.intelligence.call_profiles import PROFILES
from tests.test_llm_orchestrator import FakeBrain, turn


def _start(contact_type, name="Priya"):
    brain = FakeBrain(turn("Sure."), turn("Sure."))
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type=CONTACT_TYPE_AGENT.get(contact_type), contact_type=contact_type)
    if name:
        st.memory.flags["callee_name"] = name
    return orch, st, brain, orch.opening_message(st)


def test_every_profile_points_to_a_real_agent_and_locks_it():
    for key, p in PROFILES.items():
        assert p.agent in AGENTS and CONTACT_TYPE_AGENT[key] == p.agent and p.opener.endswith(".")


def test_page_options_are_all_known_profiles_or_contact_types():
    html = Path("app/static/voice_test.html").read_text(encoding="utf-8")
    values = re.findall(r'<option value="([a-z_]+)">', html.split('id="who"')[1].split("</select>")[0])
    assert values and all(v in PROFILES for v in values)


def test_each_kind_of_person_gets_a_different_opening():
    openings = {k: _start(k)[3] for k in PROFILES}
    assert len(set(openings.values())) == len(openings)
    assert "co-working" in openings["coworking_operator"].lower()
    assert "managed" in openings["managed_office_provider"].lower()
    assert "owners" in openings["property_owner"] and "expand" in openings["corporate_tenant"]
    assert all(o.startswith("Hi Priya") and o.endswith("Do you have a minute?") for o in openings.values())


def test_the_model_prompt_carries_only_the_script_for_who_we_are_calling():
    orch, st, brain, _ = _start("coworking_operator")
    orch.handle(st, "yes sure")
    system = brain.calls[0][0]
    assert "CO-WORKING OR FLEX-SPACE OPERATOR" in system and "vacant right now" in system
    assert "Do not ask whether they need space or have space" in system
    orch2, st2, brain2, _ = _start("corporate_tenant")
    orch2.handle(st2, "yes sure")
    s2 = brain2.calls[0][0]
    assert "THIS IS A LEAD WHO MAY NEED SPACE" in s2 and "CO-WORKING OR FLEX-SPACE OPERATOR" not in s2


def test_no_profile_keeps_the_general_script():
    orch, st, brain, opening = _start(None)
    orch.handle(st, "yes sure")
    assert "YOU ALREADY KNOW WHO YOU ARE CALLING" not in brain.calls[0][0]


@pytest.mark.parametrize("ctype,agent", [("coworking_operator", "inventory"), ("managed_office_provider", "inventory"),
                                          ("facility_manager", "management"), ("corporate_tenant", "requirement"),
                                          ("property_owner", "inventory")])
def test_api_start_uses_the_profile_agent(client, ctype, agent):
    r = client.post("/api/v1/conversations/start", json={"contact_type": ctype, "contact_name": "Priya"})
    assert r.status_code == 201 and r.json()["agent_type"] == agent


def test_rules_fallback_does_not_ask_for_a_name_we_already_have():
    from app.agents.orchestrator import Orchestrator
    o, st = Orchestrator(), SessionState(agent_type="management", contact_type="facility_manager")
    st.memory.flags["callee_name"] = "Priya"
    o.opening_message(st)
    assert "your name" not in o.handle(st, "yes").reply.lower()
