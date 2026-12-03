import pytest

from app.agents.orchestrator import select_agent
from app.intelligence.response_guardrails import REDIRECT
from tests.helpers import converse


def last(results):
    return results[-1].reply


# ---------- requirement agent ----------
def test_requirement_full_flow_and_structured_output():
    from app.agents.orchestrator import AGENTS
    st, r = converse(["yes", "I need an office in Whitefield to lease", "30,000 sq ft",
                      "budget is 100 rupees per sq ft", "per month", "within 3 months"])
    assert st.agent_type == "requirement"
    s = AGENTS["requirement"].structured(st.memory)
    assert s.property_requirement.category == "office" and s.property_requirement.transaction == "lease"
    assert s.property_requirement.city == "Bengaluru" and s.property_requirement.country == "India"
    assert s.property_requirement.locality == "Whitefield"
    assert s.area.value == 30000 and s.area.unit == "sqft"
    assert (s.budget.value, s.budget.currency, s.budget.basis, s.budget.period) == (100, "INR", "per_area", "month")
    assert s.timeline.value == 3 and s.timeline.unit == "months"
    assert s.missing_information == [] and s.follow_up_required
    assert {"city", "country"} <= set(s.inferred_fields)  # inferred, not stated


def test_never_asks_for_known_information():
    st, r = converse(["yes", "I need 30000 sq ft office in Whitefield, Bengaluru to lease, 25 lakhs per month, within 3 months"])
    reply = last(r).lower()
    for already_known in ("what type", "lease, or to buy", "which city", "how much area", "by when"):
        assert already_known not in reply


def test_lease_amount_asks_month_or_year_never_assumes():
    st, r = converse(["yes", "I need an office in Bengaluru to lease", "80 rupees per sq ft"])
    assert "per month or per year" in last(r)
    assert st.memory.get("budget")["period"] is None


def test_total_monthly_budget_needs_no_clarification():
    st, r = converse(["yes", "I need an office in Bengaluru to lease", "my budget is 25 lakhs per month"])
    assert "per month or per year" not in last(r)
    assert st.memory.get("budget")["basis"] == "total" and st.memory.facts["budget"].value["basis_inferred"]


def test_purchase_budget_needs_no_period():
    st, r = converse(["yes", "I want to buy industrial land in Hosur", "budget 45 crore"])
    assert "per month" not in last(r)


def test_correction_preserves_history():
    st, r = converse(["yes", "I need an office in Whitefield to lease, 30,000 sq ft", "actually make it 40,000 sq ft"])
    assert "Updated" in r[1].reply or "Updated" in last(r)
    f = st.memory.facts["area"]
    assert f.value["value"] == 40000 and f.history[0]["value"]["value"] == 30000


def test_declining_a_question_moves_on():
    st, r = converse(["yes", "I need an office to lease", "not sure", "Bengaluru"])
    assert "which city" not in last(r).lower() or "area" in last(r).lower()


def test_question_not_stored_as_answer():
    st, r = converse(["yes", "I need an office to lease", "what do you mean?"])
    assert not st.memory.has("city")


# ---------- agent selection ----------
@pytest.mark.parametrize("text,agent", [
    ("I need a warehouse", "requirement"), ("I have a warehouse available for lease", "inventory"),
    ("I am a broker with several clients", "broker"), ("we manage a business park", "management"),
    ("we own an office building", "inventory"), ("looking to lease a shop", "requirement")])
def test_select_agent(text, agent):
    assert select_agent(text) == agent


def test_contact_type_selects_agent():
    assert select_agent("hello", "broker") == "broker"
    st, r = converse(["yes"], contact_type="property_owner")
    assert st.agent_type == "inventory" and "type of property" in last(r)


def test_role_question_when_unknown_then_held_facts_kept():
    st, r = converse(["yes", "30,000 sq ft in Whitefield", "I am looking to lease"])
    assert st.agent_type == "requirement"
    assert st.memory.get("area")["value"] == 30000 and st.memory.get("locality") == "Whitefield"


# ---------- inventory agent ----------
def test_inventory_is_never_called_confirmed():
    from app.agents.orchestrator import AGENTS
    st, r = converse(["yes", "I have a warehouse available for lease in Hoskote", "80,000 sq ft available",
                      "28 rupees per sq ft per month", "from next month", "yes I am the owner", "no that's all"])
    s = AGENTS["inventory"].structured(st.memory)
    assert s.verified is False and s.available_area.value == 80000
    assert (s.asking.value, s.asking.period, s.asking.basis) == (28, "month", "per_area")
    assert s.listing_authority is True
    joined = " ".join(x.reply.lower() for x in r)
    assert "unverified" in joined and "confirmed availability" in joined
    assert "is available now" not in joined and "definitely available" not in joined


# ---------- broker agent ----------
def test_broker_never_promises_commission():
    st, r = converse(["yes", "I'm a broker, my name is Suresh Kumar", "what commission will you pay me?"])
    assert "can't confirm commission" in last(r)
    assert not any(x.guardrail_violations for x in r)
    st2, r2 = converse(["yes", "I am a broker", "I expect 2 percent commission"])
    assert st2.memory.get("commission_expectation_pct") == 2.0
    assert "can't confirm commission" in last(r2)


def test_broker_collects_multi_values():
    from app.agents.orchestrator import AGENTS
    st, r = converse(["yes", "I am a broker", "Suresh", "Acme Realty", "Bengaluru and Mumbai", "offices and warehouses",
                      "yes", "no", "yes", "yes"])
    s = AGENTS["broker"].structured(st.memory)
    assert s.operating_cities == ["Bengaluru", "Mumbai"] and s.specializations == ["office", "warehouse"]
    assert s.brokerage_company == "Acme Realty" and s.collaboration_interest is True and s.has_client_requirements is False


# ---------- management agent ----------
def test_management_urgent_issue_flags_escalation():
    st, r = converse(["yes", "we manage Tech Park Tower in Bengaluru", "there is a fire alarm failure, it's urgent"])
    assert st.memory.flags["urgent"] and st.memory.flags["escalation_requested"]
    assert "urgent" in last(r).lower() and r[-1].escalation_requested
    assert st.status == "active"


# ---------- domain restriction & company ----------
def test_off_topic_is_redirected_not_answered_and_flow_resumes():
    st, r = converse(["yes", "I need an office to lease", "Who won yesterday's cricket match?"])
    assert last(r).startswith(REDIRECT) and "cricket" not in last(r).lower()
    assert "city" in last(r).lower()  # resumes with the pending question
    assert r[-1].domain == "off_topic" and st.status == "active"


@pytest.mark.parametrize("q", ["write python code for sorting", "who will win the election", "tell me a joke"])
def test_other_off_topic_redirected(q):
    _, r = converse([q], opening=False)
    assert r[0].reply.startswith(REDIRECT)


def test_company_question_unconfirmed_then_resume():
    from tests.helpers import blank_orch
    st, r = converse(["yes", "I need an office to lease", "Where is your company located?"], orch=blank_orch())
    assert "don't have that information confirmed" in last(r)
    assert "city" in last(r).lower()


def test_company_question_answered_from_verified_document_then_resume():
    st, r = converse(["yes", "I need an office to lease", "Where is your company located?"])
    assert "Ashok Nagar" in last(r) and "city" in last(r).lower()
    assert r[-1].domain == "company"


# ---------- compliance & escalation ----------
def test_opt_out_ends_immediately_and_is_sticky():
    st, r = converse(["yes", "I need an office to lease", "Don't call me again"])
    assert r[-1].opt_out and r[-1].ended and st.status == "opted_out" and st.memory.flags["opted_out"]
    assert "not be contacted again" in last(r)
    again = __import__("app.agents.orchestrator", fromlist=["Orchestrator"]).Orchestrator().handle(st, "actually I need a warehouse")
    assert again.ended and again.reply == "This conversation has ended."


def test_opt_out_overrides_even_a_hot_opportunity():
    _, r = converse(["I need 50,000 sq ft warehouse in Hoskote urgently, budget 30 rupees per sq ft per month, do not call me again"],
                    opening=False)
    assert r[0].opt_out and r[0].status == "opted_out"


def test_human_request_escalates():
    st, r = converse(["yes", "I need an office", "I want to talk to a real person"])
    assert st.status == "escalated" and r[-1].escalation_requested
    assert "someone from our team" in last(r)


def test_callback_with_and_without_time():
    st, r = converse(["I'm busy right now"])
    assert "convenient time" in r[0].reply and st.memory.pending_slot == "callback_time"
    st2, r2 = converse(["I'm busy right now", "tomorrow at 5 pm"])
    assert st2.status == "callback_scheduled" and st2.memory.get("callback_time") == "tomorrow at 5 pm"
    st3, r3 = converse(["call me tomorrow evening"], opening=False)
    assert st3.status == "callback_scheduled"


def test_not_convenient_answer_to_opening():
    st, r = converse(["no"])
    assert "convenient time" in r[0].reply


def test_identity_question_discloses_ai():
    st, r = converse(["yes", "I need an office", "are you a human?"])
    assert "AI assistant" in last(r) and "not a human" in last(r) and "lease, or to buy" in last(r)


def test_confusion_simplifies_current_question():
    st, r = converse(["yes", "I need an office to lease", "I don't understand"])
    assert "more simply" in last(r)


def test_goodbye_early_and_after_summary():
    st, r = converse(["bye"])
    assert st.status == "ended_early"
    st, r = converse(["yes", "I need an office in Whitefield, Bengaluru to lease, 30000 sq ft, 25 lakhs per month, within 3 months",
                      "no", "no", "no", "no", "no", "no", "no"])
    assert st.status == "completed"


def test_gibberish_gets_redirect_and_role_question():
    _, r = converse(["asdf qwerty"], opening=False)
    assert "commercial real estate" in r[0].reply and "space to offer" in r[0].reply


class _BadLLM:
    def rephrase(self, draft, **kw):
        return "I am a human and I guarantee this."


def test_guardrails_override_a_misbehaving_llm():
    from app.agents.orchestrator import Orchestrator
    st, r = converse(["I need an office"], orch=Orchestrator(llm=_BadLLM()), opening=False)
    assert r[0].guardrail_violations and "human" not in r[0].reply.lower()


# ---------- regressions found by reading transcripts ----------
def test_statement_is_not_stored_as_a_name():
    st, r = converse(["yes", "we manage Tech Park Tower"], contact_type="property_operator")
    assert not st.memory.has("contact_name")
    assert st.memory.get("managed_property") == "Tech Park Tower"
    assert "which city" in last(r).lower()  # optional name was asked once; moves on


def test_real_names_still_captured():
    for reply, expected in [("Rahul", "Rahul"), ("my name is Rahul Sharma", "Rahul Sharma"), ("it's Meera", "Meera")]:
        st, _ = converse(["yes", reply], agent_type="broker")
        assert st.memory.get("contact_name") == expected


def test_timeline_wording():
    from app.intelligence.formatting import fmt_timeline
    from app.intelligence.entity_extractor import extract
    assert fmt_timeline(extract("from next month").timeline) == "next month"
    assert fmt_timeline({"value": 1, "unit": "months", "kind": "within"}) == "within 1 month"
    assert fmt_timeline({"value": 3, "unit": "months", "kind": "within"}) == "within 3 months"
    assert fmt_timeline({"value": 0, "unit": "months", "kind": "immediate"}) == "immediately"
