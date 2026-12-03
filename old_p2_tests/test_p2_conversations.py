"""Phase 2 end to end: the orchestrator, the four agents, safety flows and the HTTP API."""
import pytest

from app.api.v1.conversations import store as api_store
from app.core import enums as E
from app.intelligence.llm_provider import MockLLM
from app.intelligence.memory import ConversationState
from app.intelligence.orchestrator import Orchestrator
from app.intelligence.response_guardrails import REDIRECT, SAFE_FALLBACK


class Chat:
    def __init__(self, llm=None, contact_type=None):
        self.orch, self.state, self.log = Orchestrator(llm=llm), ConversationState(), []
        self.turn = self.orch.start(self.state, contact_type)

    def say(self, *messages):
        for m in messages:
            self.turn = self.orch.handle(self.state, m)
            self.log.append((m, self.turn.reply))
        return self.turn

    @property
    def reply(self):
        return self.turn.reply

    def event_types(self):
        return [e["type"] for e in self.turn.events]


# ------------------------------------------------------------------- opening
def test_opening_identifies_as_ai_and_asks_for_role():
    c = Chat()
    assert "AI assistant" in c.reply and "broker or an investor" in c.reply
    assert c.state.stage == "discovery"


def test_known_contact_type_selects_agent_but_caller_can_override():
    c = Chat(contact_type="property_owner")
    assert c.state.role == "inventory" and "type of property do you have" in c.reply
    c.say("Actually I'm looking to lease an office")  # a requirement, not a listing
    assert c.state.role == "inventory"  # weak signal does not override a hint
    c = Chat(contact_type="corporate_tenant")
    c.say("I'm a broker")
    assert c.state.role == "broker"


# ------------------------------------------------------- requirement agent
def test_requirement_full_flow_matches_phase1_shape():
    c = Chat()
    c.say("I need 30,000 sq ft office space in Whitefield to lease")
    assert c.state.role == "requirement" and "budget" in c.reply
    c.say("100 per sq ft")
    assert "per month or per year" in c.reply            # period is never assumed
    c.say("month")
    assert "How soon" in c.reply                        # basis already known from "per sq ft"
    c.say("three months")
    assert "your name" in c.reply
    c.say("Rahul Sharma")
    assert c.state.stage == "confirming"
    assert "30,000 sq ft of office space in Whitefield, Bengaluru" in c.reply
    assert "₹100 per sq ft per month (assuming rupees)" in c.reply and "within 3 months" in c.reply
    c.say("yes")
    assert c.state.stage == "complete" and "Thank you, Rahul Sharma" in c.reply
    rec = c.turn.result["record"]
    assert rec == {"category": "office", "transaction_type": "lease", "country": "India", "city": "Bengaluru",
                   "locality": "Whitefield", "building_grade": None, "preferred_language": "en",
                   "possession_within_months": 3, "area_unit": "sqft", "area_min": 30000.0, "area_max": 30000.0,
                   "currency": "INR", "budget_min": None, "budget_max": 100.0, "budget_basis": "per_area",
                   "budget_period": "month",
                   "attributes": {"area_stated": "single figure", "budget_original_text": "100",
                                  "budget_area_unit": "sqft", "timeline": {"value": 3, "unit": "months", "kind": "within"}}}
    assert any("currency assumed" in n for n in c.turn.result["needs_review"])
    assert "enquiry_complete" in c.event_types()


def test_record_is_accepted_by_the_phase1_requirement_api(client, owner):
    c = Chat()
    c.say("I need 30,000 sq ft office in Whitefield to lease", "100 rupees per sq ft per month", "three months", "no", "yes")
    rec = c.turn.result["record"]
    r = client.post("/api/v1/requirements", json={**rec, "contact_id": owner["id"]})
    assert r.status_code == 201, r.text


def test_lease_budget_asks_for_basis_when_unknown():
    c = Chat()
    c.say("I need a warehouse in Hoskote to lease", "50,000 sq ft", "25 lakhs per month")
    assert "total amount, or per sq ft" in c.reply
    c.say("total")
    assert "How soon" in c.reply
    assert c.state.slots["money"]["basis"] == "total" and c.state.slots["money"]["period"] == "month"


def test_buy_does_not_ask_for_rent_period():
    c = Chat()
    c.say("I want to buy 5 acres of industrial land in Hosur for 45 crore")
    assert c.state.role == "requirement" and "How soon" in c.reply


def test_land_size_requires_an_explicit_unit():
    c = Chat()
    c.say("I want to buy commercial land in Hosur for 45 crore")
    assert "unit" in c.reply
    c.say("500")
    assert c.state.slots.get("area") is None and "unit" in c.reply  # no unit guessed for land


def test_correction_at_confirmation():
    c = Chat()
    c.say("I need an office in Whitefield to lease", "20000 sq ft", "90 rupees per sq ft per month", "2 months", "no")
    assert c.state.stage == "confirming"
    c.say("no")
    assert c.state.pending == "correction" and "change" in c.reply
    c.say("actually it should be Indiranagar")
    assert c.state.stage == "confirming" and "Indiranagar" in c.reply and "Whitefield" not in c.reply


def test_declined_and_unknown_answers_are_recorded_not_invented():
    c = Chat()
    c.say("I need an office in Whitefield to lease", "not sure about size", "no idea on budget")
    assert "size" in c.state.skipped and "budget" in c.state.skipped
    c.say("2 months", "no")
    assert c.state.stage == "confirming" and "budget of" not in c.reply  # nothing invented for the unknowns
    c.say("yes")
    assert "not provided: size, budget" in c.turn.result["needs_review"]


def test_a_question_is_never_asked_more_than_twice():
    c = Chat()
    c.say("I need an office to lease")
    for _ in range(4):
        c.say("hmm maybe")
    assert c.state.ask_counts["location"] <= 2


# --------------------------------------------------------- inventory agent
def test_inventory_is_always_unverified_and_never_confirmed():
    c = Chat()
    c.say("I own a warehouse in Hoskote", "50,000 square feet", "lease", "25 lakhs", "per month", "total", "immediately", "no")
    assert c.state.stage == "confirming" and "unverified" in c.reply
    c.say("yes")
    rec = c.turn.result["record"]
    assert rec["inventory"]["verified"] is False and rec["inventory"]["transaction_type"] == "lease"
    assert rec["inventory"]["asking_rent"] == 2500000.0 and rec["inventory"]["rent_period"] == "month"
    assert "unverified" in c.reply and "available now" not in c.reply.lower()


def test_sale_listing_uses_asking_price_not_rent():
    c = Chat()
    c.say("I want to sell my building in Indiranagar", "office", "12,000 sq ft", "9 crore", "next month", "no", "yes")
    inv = c.turn.result["record"]["inventory"]
    assert inv["transaction_type"] == "sell" and inv["asking_price"] == 90000000.0 and "asking_rent" not in inv


# ---------------------------------------------------------- investor agent
def test_investor_flow_defaults_to_investment_and_collects_cities():
    c = Chat()
    c.say("I'm an investor looking at warehouses in Hosur and Bengaluru")
    assert c.state.role == "investor" and "investment amount" in c.reply
    c.say("50 crore", "within 6 months", "Meera Rao", "yes")
    rec = c.turn.result["record"]
    assert rec["cities"] == ["Hosur", "Bengaluru"] and rec["amount_max"] == 5e8 and rec["currency"] == "INR"
    assert "Thank you, Meera Rao" in c.reply


# ------------------------------------------------------------ broker agent
def test_broker_commission_is_noted_never_promised():
    c = Chat()
    c.say("I'm a broker", "I have a client requirement", "warehouse in Hosur")
    c.say("what commission do you pay? we expect 2 percent")
    assert "can't commit" in c.reply and "2%" in c.reply and "commission_mentioned" in c.event_types()
    assert c.state.slots["commission_pct"] == 2.0 and c.state.slots.get("area") is None  # "2" is not an area
    c.say("skip", "yes")
    assert "stated_commission_pct" in c.turn.result["record"] and "nothing was agreed" in c.turn.result["record"]["note"]


# ----------------------------------------------------------- domain gating
def test_off_topic_is_redirected_and_conversation_resumes():
    c = Chat()
    c.say("I need an office in Whitefield to lease")
    question = c.state.last_question
    c.say("Who won the cricket match yesterday?")
    assert c.reply.startswith(REDIRECT) and c.reply.endswith(question)
    assert c.turn.domain == "off_topic" and c.state.pending == "size"
    c.say("write python code to sort a list")
    assert c.reply.startswith(REDIRECT)


def test_repeated_off_topic_offers_a_person():
    c = Chat()
    c.say("what's the weather", "tell me a joke", "who is the prime minister")
    assert "someone from our team" in c.reply


def test_mixed_message_only_acts_on_the_business_part():
    c = Chat()
    c.say("I need an office in Whitefield, also who won the cricket match")
    assert "cricket" not in c.reply.lower() and c.state.slots["property_category"] == "office"


def test_company_questions_use_verified_knowledge_only():
    c = Chat()
    c.say("where is your company located?")
    assert "don't have that information confirmed" in c.reply and "knowledge_gap" in c.event_types()
    assert "Bengaluru" not in c.reply and "Mumbai" not in c.reply  # nothing invented


# -------------------------------------------------------------- safety flows
def test_opt_out_stops_everything_even_after_the_end():
    c = Chat()
    c.say("I need an office in Whitefield to lease", "don't call me again")
    assert c.state.stage == "ended" and c.state.flags["opt_out"] and "opt_out" in c.event_types()
    c.say("stop calling me")
    assert "opt_out" not in c.event_types()  # recorded once
    c.say("I need a warehouse")
    assert "ended" in c.reply


def test_dont_call_me_now_is_a_callback_not_an_opt_out():
    c = Chat()
    c.say("don't call me now, call me tomorrow")
    assert "opt_out" not in c.event_types() and "callback_requested" in c.event_types()
    assert "tomorrow" in c.reply and not c.state.flags.get("opt_out")


def test_callback_without_time_asks_when():
    c = Chat()
    c.say("I'm busy right now")
    assert "good time" in c.reply and c.state.stage != "ended"


def test_human_request_hands_off_and_keeps_collected_details():
    c = Chat()
    c.say("I need an office in Whitefield to lease", "I want to speak to a human")
    assert "someone from our team" in c.reply
    ev = next(e for e in c.turn.events if e["type"] == "human_handoff")
    assert ev["slots"]["locality"] == "Whitefield"


def test_identity_question_is_answered_honestly_and_flow_continues():
    c = Chat()
    c.say("I need an office to lease", "are you a robot?")
    assert "AI assistant" in c.reply and "not a person" in c.reply and c.reply.endswith(c.state.last_question)


def test_urgent_report_escalates_then_captures_details():
    c = Chat()
    c.say("there is a gas leak in my building")
    assert "urgent" in c.reply and {"urgent", "human_handoff"} <= set(c.event_types())
    c.say("Tower A in Whitefield")
    assert "passed that to our team" in c.reply and c.state.flags["urgent_details"] == "Tower A in Whitefield"


def test_fire_safety_requirement_is_not_an_emergency():
    c = Chat()
    c.say("I need a warehouse with fire safety systems in Hoskote")
    assert "urgent" not in c.reply and "urgent" not in c.event_types()


def test_confusion_rephrases_then_escalates():
    c = Chat()
    c.say("I need an office to lease")
    q = c.state.last_question
    c.say("I don't understand")
    assert q in c.reply
    c.say("what do you mean")
    assert "someone from our team" in c.reply


def test_goodbye_keeps_partial_details():
    c = Chat()
    c.say("I need an office in Whitefield to lease", "thanks, that's all")
    assert c.state.stage == "ended" and "partial_capture" in c.event_types()


def test_gibberish_leads_to_handoff_not_a_loop():
    c = Chat()
    c.say("asdf", "qwerty", "zxcv")
    assert "someone from our team" in c.reply


def test_empty_message_is_handled():
    c = Chat()
    assert "didn't catch" in c.say("   ").reply


# ------------------------------------------------- guardrails over the LLM
@pytest.mark.parametrize("bad", ["I'm a real person and the office is currently available, guaranteed.",
                                 "We will pay you a 3% commission.", ""])
def test_unsafe_llm_output_never_reaches_the_caller(bad):
    message = "I need an office in Whitefield to lease"
    expected = Chat().say(message).reply                  # what the rule-based draft says
    c = Chat(llm=MockLLM(responder=lambda req: bad))
    t = c.say(message)
    assert t.reply == expected and t.violations and "guardrail" in c.event_types()
    if bad:
        assert bad not in t.reply


def test_llm_failure_falls_back_to_the_draft():
    def boom(_):
        raise RuntimeError("provider down")
    c = Chat(llm=MockLLM(responder=boom))
    assert "AI assistant" in c.reply
    assert "budget" in c.say("I need 20000 sq ft office in Whitefield to lease").reply


def test_off_topic_llm_reply_is_replaced():
    llm = MockLLM(responder=lambda req: "Sure! The cricket score was 250." if "cricket" in req.history[-1]["content"] else req.draft)
    c = Chat(llm=llm)
    c.say("who won the cricket match")
    assert c.reply.startswith(REDIRECT) and "250" not in c.reply


def test_llm_receives_system_prompt_history_and_draft():
    llm = MockLLM()
    c = Chat(llm=llm)
    c.say("I need an office in Whitefield to lease")
    req = llm.calls[-1]
    assert "Never claim to be a human" in req.system_prompt and req.draft == c.reply
    assert req.history[-1]["content"] == "I need an office in Whitefield to lease"


# ------------------------------------------------------------------------ API
@pytest.fixture
def clean_store():
    api_store.clear()
    yield
    api_store.clear()


def test_api_requires_key(anon_client):
    assert anon_client.post("/api/v1/conversations").status_code == 401


def test_api_full_conversation(client, clean_store):
    r = client.post("/api/v1/conversations")
    assert r.status_code == 201
    cid = r.json()["conversation_id"]
    assert "AI assistant" in r.json()["reply"]
    for text in ["I need 20000 sq ft office in Whitefield to lease", "90 rupees per sq ft per month", "2 months", "no", "yes"]:
        r = client.post(f"/api/v1/conversations/{cid}/messages", json={"text": text})
        assert r.status_code == 200
    body = r.json()
    assert body["stage"] == "complete" and body["role"] == "requirement"
    assert body["result"]["record"]["category"] == "office"
    saved = client.get(f"/api/v1/conversations/{cid}").json()
    assert len(saved["turns"]) >= 10 and saved["slots"]["city"] == "Bengaluru"
    assert client.delete(f"/api/v1/conversations/{cid}").status_code == 204
    assert client.get(f"/api/v1/conversations/{cid}").status_code == 404


def test_api_known_contact_selects_the_agent(client, clean_store, owner):
    r = client.post("/api/v1/conversations", json={"contact_id": owner["id"]})
    assert r.json()["role"] == "inventory"
    r = client.post("/api/v1/conversations", json={"contact_id": "00000000-0000-4000-8000-000000000000"})
    assert r.status_code == 422


def test_api_validation(client, clean_store):
    cid = client.post("/api/v1/conversations").json()["conversation_id"]
    assert client.post(f"/api/v1/conversations/{cid}/messages", json={"text": ""}).status_code == 422
    assert client.post(f"/api/v1/conversations/{cid}/messages", json={"text": "x" * 2001}).status_code == 422
    assert client.post("/api/v1/conversations/nope/messages", json={"text": "hi"}).status_code == 404


def test_contact_types_all_map_to_an_agent():
    from app.intelligence.routing import CONTACT_TYPE_ROLE
    assert {t.value for t in E.ContactType} == set(CONTACT_TYPE_ROLE)
