"""Phase 2 building blocks: extraction, domain, intent, guardrails, knowledge, formatting."""
import json

import pytest

from app.intelligence.company_knowledge import UNKNOWN, CompanyKnowledge
from app.intelligence.domain_classifier import Domain, classify_domain
from app.intelligence.entity_extractor import extract
from app.intelligence.formatting import fmt_area, fmt_money, fmt_timeline, timeline_to_months
from app.intelligence.human_escalation import is_urgent
from app.intelligence.intent_detector import Intent, detect_intent
from app.intelligence.llm_provider import MockLLM, get_llm_provider
from app.intelligence.memory import ConversationState, ConversationStore
from app.intelligence.response_guardrails import REDIRECT, SAFE_FALLBACK, validate_response


# ---------------------------------------------------------------- extraction
def test_extract_full_requirement_sentence():
    e = extract("I need 30,000 sq ft office space in Whitefield to lease, budget 100 rupees per sq ft per month, within 3 months")
    assert (e.property_category, e.transaction_type, e.city, e.locality) == ("office", "lease", "Bengaluru", "Whitefield")
    assert e.city_inferred and e.area == {"value": 30000.0, "unit": "sqft"}
    assert e.money["value"] == 100 and e.money["period"] == "month" and e.money["basis"] == "per_area"
    assert e.timeline == {"value": 3, "unit": "months", "kind": "within"}


@pytest.mark.parametrize("text,expected", [
    ("1 lakh sq ft warehouse", 100000), ("50k sqft", 50000), ("around 50,000 square feet", 50000)])
def test_extract_area_scales(text, expected):
    assert extract(text).area["value"] == expected


def test_extract_ranges_currencies_and_units_are_preserved():
    assert extract("30000 to 40000 sqft").area == {"min": 30000.0, "max": 40000.0, "unit": "sqft"}
    m = extract("AED 45 per sqm per year in Dubai").money
    assert (m["currency"], m["period"], m["area_unit"]) == ("AED", "year", "sqm")
    assert extract("5 acres of industrial land in Hosur for 45 crore").money["value"] == 45e7
    assert extract("25 lakhs per month").money["basis"] is None  # never assumed


def test_nothing_is_invented():
    assert extract("I'm looking for something").empty()
    assert extract("three months").timeline is None  # bare only when the question is pending


def test_bare_answers_only_when_pending():
    assert extract("three months", timeline_pending=True).timeline["value"] == 3
    m = extract("100 per sq ft per month", bare_currency="INR").money
    assert m["currency_assumed"] and m["basis"] == "per_area" and m["period"] == "month"
    assert extract("100 per sq ft per month").money is None
    a = extract("30000", bare_area_unit="sqft").area
    assert a["unit_assumed"] and a["value"] == 30000


@pytest.mark.parametrize("text", ["we expect 2 percent", "I need it in 3 months", "5% please", "on the 4th floor 3 floors"])
def test_bare_numbers_ignore_percentages_and_durations(text):
    assert extract(text, bare_area_unit="sqft").area is None
    assert extract(text, bare_currency="INR").money is None


def test_name_extraction_rejects_non_names():
    assert extract("my name is Rahul Sharma").contact_name == "Rahul Sharma"
    assert extract("I'm Interested in offices").contact_name is None
    assert extract("this is Hoskote").contact_name is None


def test_localities_and_commission():
    assert extract("near HSR Layout").locality == "HSR Layout"
    assert extract("brokerage 2 percent commission").commission_pct == 2.0


# ------------------------------------------------------------ domain / intent
@pytest.mark.parametrize("text,domain", [
    ("Who won yesterday's cricket match?", Domain.OFF_TOPIC), ("write python code to sort a list", Domain.OFF_TOPIC),
    ("What's the weather today", Domain.OFF_TOPIC), ("I need a warehouse", Domain.CRE),
    ("where is your company located?", Domain.COMPANY), ("what properties do you handle?", Domain.COMPANY),
    ("hello", Domain.SMALL_TALK), ("Whitefield", Domain.UNKNOWN),
    ("I need an office, also who won the cricket match", Domain.CRE)])
def test_domain(text, domain):
    assert classify_domain(text)[0] == domain


def test_short_answers_are_business_once_in_conversation():
    assert classify_domain("Whitefield", in_conversation=True)[0] == Domain.CRE


@pytest.mark.parametrize("text,intent", [
    ("don't call me again", Intent.OPT_OUT), ("stop calling me", Intent.OPT_OUT),
    ("don't call me now", Intent.CALLBACK), ("call me tomorrow", Intent.CALLBACK),
    ("are you a robot?", Intent.ASK_IDENTITY), ("I want to speak to a human", Intent.HUMAN_REQUEST),
    ("I don't understand", Intent.CONFUSED), ("no that's all", Intent.GOODBYE),
    ("yes", Intent.AFFIRM), ("no", Intent.DENY), ("I need an office", Intent.INFORMATION)])
def test_intent(text, intent):
    assert detect_intent(text) == intent


def test_urgent_ignores_property_specifications():
    assert is_urgent("there is a gas leak in the building")
    assert not is_urgent("I need a warehouse with fire safety systems and power backup")


# ------------------------------------------------------------------ guardrails
@pytest.mark.parametrize("text,violation", [
    ("I'm a real person, happy to help", "claims_to_be_human"),
    ("This is guaranteed to work", "guarantee"),
    ("We will pay you a 2% commission", "commission_promise"),
    ("The property is currently available", "confirmed_availability"),
    ("Let me tell you about the cricket score", "off_topic_content"), ("", "empty"), ("x" * 800, "too_long")])
def test_guardrails_block(text, violation):
    r = validate_response(text)
    assert not r.ok and violation in r.violations and r.text == SAFE_FALLBACK


def test_guardrails_allow_normal_and_require_redirect_for_off_topic():
    assert validate_response("Which city are you considering?").ok
    assert validate_response(REDIRECT + " Which city?", domain="off_topic").ok
    assert "off_topic_not_redirected" in validate_response("Sure, here you go.", domain="off_topic").violations


# ------------------------------------------------------------------- knowledge
def test_shipped_placeholders_never_produce_facts():
    kb = CompanyKnowledge()
    assert kb.company_name is None
    for q in ("where is your company located?", "what services do you offer?", "how can I contact you?",
              "which countries do you operate in?", "do you work with brokers?", "what do you do?"):
        assert kb.answer(q) == UNKNOWN


def test_knowledge_answers_only_from_filled_values(tmp_path):
    (tmp_path / "company_profile.json").write_text(json.dumps({"company_name": "Acme Realty", "what_we_do": "We advise on commercial property."}))
    (tmp_path / "company_services.json").write_text(json.dumps({"works_with_brokers": True, "property_types_handled": ["offices", "warehouses"]}))
    (tmp_path / "company_locations.json").write_text(json.dumps({"head_office_address": None, "operating_cities": ["Bengaluru", "Dubai"]}))
    (tmp_path / "company_faq.json").write_text(json.dumps({"faqs": [{"keywords": ["site visit"], "answer": "Site visits are arranged by our team."}]}))
    kb = CompanyKnowledge(tmp_path)
    assert kb.company_name == "Acme Realty"
    assert kb.answer("what do you do?") == "We advise on commercial property."
    assert kb.answer("do you work with brokers?") == "Yes, we work with brokers."
    assert kb.answer("what properties do you handle?") == "We handle offices and warehouses."
    assert kb.answer("which cities do you operate in?") == "We operate in Bengaluru and Dubai."
    assert kb.answer("can I book a site visit?") == "Site visits are arranged by our team."
    assert kb.answer("where is your office?") == UNKNOWN  # address left null


# ----------------------------------------------------- formatting / llm / memory
def test_formatting_keeps_original_units():
    assert fmt_money({"value": 100.0, "currency": "INR", "min": None, "period": "month", "basis": "per_area",
                      "area_unit": "sqft"}) == "₹100 per sq ft per month"
    assert fmt_money({"value": 2500000.0, "currency": "INR", "min": None, "period": "month", "basis": "total"}) == "₹25 lakh per month in total"
    assert fmt_money({"value": 45.0, "currency": "AED", "min": None, "period": "year", "basis": "per_area",
                      "area_unit": "sqm"}) == "AED 45 per sq m per year"
    assert fmt_area({"min": 30000.0, "max": 40000.0, "unit": "sqft"}) == "30,000 to 40,000 sq ft"
    assert fmt_area({"value": 5.0, "unit": "acre"}) == "5 acres"
    assert fmt_timeline({"value": 1, "unit": "months", "kind": "within"}) == "within 1 month"
    assert timeline_to_months({"value": 2, "unit": "years", "kind": "within"}) == 24
    assert timeline_to_months({"value": 45, "unit": "days", "kind": "within"}) == 2


def test_llm_provider_selection():
    assert isinstance(get_llm_provider("mock"), MockLLM)
    with pytest.raises(NotImplementedError):
        get_llm_provider("something-else")


def test_memory_roundtrip_and_store():
    store = ConversationStore()
    s = store.create()
    s.slots["city"] = "Bengaluru"
    s.add("user", "hello")
    clone = ConversationState.from_dict(json.loads(json.dumps(s.to_dict())))
    assert clone.slots == s.slots and clone.turns[0].text == "hello"
    assert store.get(s.id) is s and store.delete(s.id) and store.get(s.id) is None
