import json

import pytest

from app.intelligence.company_knowledge import UNKNOWN, CompanyKnowledge
from app.intelligence.response_guardrails import REDIRECT, SAFE_FALLBACK, validate_response

QUESTIONS = ["Where is your company located?", "What does your company do?", "Which countries do you operate in?",
             "What services do you offer?", "Do you work with brokers?", "What types of properties do you handle?",
             "How can I contact your company?"]


BLANK = __import__("pathlib").Path(__file__).parent / "blank_kb"


@pytest.mark.parametrize("q", QUESTIONS)
def test_empty_knowledge_never_invents_facts(q):
    assert CompanyKnowledge(BLANK).answer(q) == UNKNOWN


def test_shipped_kb_is_the_employer_supplied_document():
    kb = CompanyKnowledge()
    assert kb.company_name == "Login Realty"
    for name, data in kb.data.items():
        assert "Supplied by the employer" in data["_status"], name
    assert "Ashok Nagar" in kb.data["company_locations"]["head_office_address"]
    assert kb.data["company_contact_details"]["email"] == "info@loginrealty.com"
    assert len(kb.data["company_services"]["services"]) == 14


def test_real_answers_come_only_from_the_document():
    kb = CompanyKnowledge()
    assert "Beary's Horizon" in kb.answer("Where is your company located?")
    assert "Login Realty" in kb.answer("What does your company do?")
    assert "Coworking Spaces" in kb.answer("What services do you offer?")
    assert "+91 82776 72275" in kb.answer("How can I contact your company?")
    assert "info@loginrealty.com" in kb.answer("How can I contact your company?")
    assert "K.P. Shetty" in kb.answer("Who is the founder?")
    assert "as advertised by the company" in kb.answer("do you charge brokerage?").lower()
    assert "Whitefield" in kb.answer("which areas do you cover?")
    assert "GCC" in kb.answer("do you do GCC setup")


@pytest.mark.parametrize("q", ["Do you work with brokers?", "How many employees do you have?", "What is your annual revenue?",
                               "What is the rent of your Whitefield building?", "Do you have a Mumbai office?"])
def test_facts_not_in_the_document_are_never_guessed(q):
    assert CompanyKnowledge().answer(q) == UNKNOWN


def test_verified_kb_is_used(tmp_path):
    files = {
        "company_profile": {"company_name": "Test Realty", "what_we_do": "We advise on commercial property."},
        "company_services": {"services": ["leasing", "sales"], "property_types_handled": ["offices"], "works_with_brokers": True},
        "company_locations": {"head_office_address": "1 Test Road", "operating_countries": ["India"], "operating_cities": ["Bengaluru"]},
        "company_faq": {"faqs": [{"keywords": ["parking policy"], "answer": "Ask the site team."}]},
        "company_policies": {}, "company_contact_details": {"phone": "000", "email": "a@b.invalid"},
    }
    for n, d in files.items():
        (tmp_path / f"{n}.json").write_text(json.dumps(d))
    kb = CompanyKnowledge(tmp_path)
    assert kb.company_name == "Test Realty"
    assert "1 Test Road" in kb.answer("Where is your company located?")
    assert "leasing and sales" in kb.answer("What services do you offer?")
    assert kb.answer("Do you work with brokers?") == "Yes, we work with brokers."
    assert "India" in kb.answer("Which countries do you operate in?")
    assert "a@b.invalid" in kb.answer("How can I contact your company?")
    assert kb.answer("what is your parking policy") == "Ask the site team."
    assert kb.answer("What is your annual revenue?") == UNKNOWN


@pytest.mark.parametrize("bad", [
    "I'm a human being.", "We guarantee 20% returns.", "I will pay you a commission of 2%.",
    "The warehouse is definitely available.", "", "x" * 800, "The cricket match was great."])
def test_guardrails_block_unsafe_text(bad):
    r = validate_response(bad)
    assert not r.ok and r.text == SAFE_FALLBACK and r.violations


def test_guardrails_allow_normal_and_enforce_redirect():
    assert validate_response("Which city are you considering?").ok
    assert validate_response(REDIRECT + " Which city?", domain="off_topic").ok
    assert not validate_response("Sure, here is a chatty answer.", domain="off_topic").ok
