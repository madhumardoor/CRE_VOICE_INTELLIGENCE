"""Regression tests from a real test session where casual messages broke the bot."""
import pytest

from app.intelligence.response_guardrails import REDIRECT
from app.intelligence.text_normalizer import normalize_chat
from tests.helpers import converse


def test_normalizer_expands_shortcuts_only_for_matching():
    assert normalize_chat("who are u") == "who are you"
    assert normalize_chat("im not available , dont call") == "i'm not available, don't call"
    assert normalize_chat("Rahul r here") == "Rahul are here"


def test_who_are_you_is_answered_even_with_a_yes():
    st, r = converse(["Yes, May i know who are u"])
    assert "AI assistant" in r[0].reply and "not a human" in r[0].reply
    assert "convenient time" in r[0].reply and st.memory.pending_slot == "convenient_time"


def test_small_talk_is_not_taken_as_an_answer():
    st, r = converse(["yes", "I just had my lunch"])
    assert "commercial real estate" in r[1].reply and "space to offer" in r[1].reply
    assert not st.memory.facts


def test_deny_to_a_non_yes_no_question_gets_honest_feedback():
    st, r = converse(["yes", "I'm looking for retail space", "No im goint for walk"])
    assert r[2].reply.startswith("Sorry, I didn't quite catch that")
    assert "rent the space, or buy it" in r[2].reply


def test_second_miss_moves_on_instead_of_looping():
    st, r = converse(["yes", "I'm looking for retail space", "blah blah", "purple monkey"])
    assert "come back to that" in r[3].reply and "  " not in r[3].reply
    assert not st.memory.has("transaction_type")


@pytest.mark.parametrize("junk", ["I just had my lunch", "im not available now", "what do u mean", "stupid", "stop this"])
def test_junk_is_never_stored_as_a_city(junk):
    st, _ = converse(["yes", "I need an office to lease", junk])
    assert not st.memory.has("city") and not st.memory.has("locality")


def test_unknown_place_needs_capital_or_a_second_try():
    st, r = converse(["yes", "I need an office to lease", "sirsi"])
    assert not st.memory.has("city") and r[2].reply.startswith("Sorry, I didn't quite catch")
    st, r = converse(["yes", "I need an office to lease", "sirsi", "sirsi"])
    assert st.memory.get("city") == "Sirsi"
    st, r = converse(["yes", "I need an office to lease", "Sirsi"])
    assert st.memory.get("city") == "Sirsi"


def test_not_available_now_asks_when_then_schedules():
    st, r = converse(["yes", "im not available now"])
    assert "convenient time" in r[1].reply and st.status == "active"
    st, r = converse(["yes", "im not available now", "in the evening"])
    assert st.status == "callback_scheduled" and st.memory.get("callback_time") == "in the evening"


def test_stop_this_ends_politely_and_offers_real_opt_out():
    st, r = converse(["yes", "I need an office", "stop this"])
    assert st.status == "ended_by_customer" and "prefer not to receive calls" in r[2].reply
    assert not st.memory.flags.get("opted_out")  # not assumed: customer must say so


@pytest.mark.parametrize("text", ["leave me alone", "go away", "stop bothering me"])
def test_leave_me_alone_is_a_real_opt_out(text):
    st, r = converse(["yes", text])
    assert r[1].opt_out and st.status == "opted_out"


def test_upset_customer_gets_apology_then_polite_close():
    st, r = converse(["yes", "I need an office", "stupid"])
    assert "apologize" in r[2].reply and "call at another time" in r[2].reply and st.status == "active"
    st, r = converse(["yes", "I need an office", "stupid", "not at all accurate"])
    assert st.status == "closed_politely" and "Goodbye" in r[3].reply


def test_upset_wording_never_argued_with():
    _, r = converse(["yes", "you are useless"])
    assert "apologize" in r[1].reply.lower() and not r[1].guardrail_violations


def test_complaint_with_real_information_still_processed():
    st, r = converse(["yes", "this is slow but I need 5000 sq ft office to lease"])
    assert st.memory.get("area")["value"] == 5000


def test_off_topic_still_redirects_after_these_changes():
    _, r = converse(["Who won yesterday's cricket match?"], opening=False)
    assert r[0].reply.startswith(REDIRECT)


# ---------- second real session ----------
def test_how_are_you_is_a_courtesy_not_off_topic():
    _, r = converse(["yes", "how are you"])
    assert r[1].reply.startswith("I'm doing well, thank you for asking.")
    assert "commercial space" in r[1].reply and not r[1].reply.startswith(REDIRECT)


def test_lunch_question_is_still_redirected():
    _, r = converse(["yes", "had your lunch"])
    assert "commercial real estate" in r[1].reply and "doing well" not in r[1].reply


def test_where_are_you_from_is_a_company_question():
    _, r = converse(["yes", "where are you from"])
    assert r[1].domain == "company" and "Ashok Nagar" in r[1].reply
    from tests.helpers import blank_orch
    _, r = converse(["yes", "where are you from"], orch=blank_orch())
    assert "don't have that information confirmed" in r[1].reply


@pytest.mark.parametrize("text,name", [("my name is geetha", "Geetha"), ("My name is Rahul Sharma", "Rahul Sharma"),
                                       ("my name is geetha and I need an office", "Geetha")])
def test_name_given_before_role_is_kept_and_acknowledged(text, name):
    st, r = converse(["yes", text])
    assert st.memory.get("contact_name") == name and f"Nice to meet you, {name}" in r[1].reply


def test_name_is_not_asked_again_later():
    st, r = converse(["yes", "my name is geetha", "I need an office to lease"])
    assert "name" not in r[2].reply.lower().replace("noted", "")
    assert st.memory.get("contact_name") == "Geetha"


def test_call_me_later_is_not_a_name():
    st, _ = converse(["yes", "call me later"])
    assert not st.memory.has("contact_name")


def test_customer_changing_role_is_followed_and_facts_kept():
    st, r = converse(["yes", "i have retail space", "im looking for retail space"])
    assert st.agent_type == "requirement" and "adjust" in r[2].reply
    assert st.memory.get("property_category") == "retail"
    assert "lease, or to buy" in r[2].reply  # asks the seeker's question, not the owner's


def test_invalid_transaction_dropped_on_role_change():
    st, _ = converse(["yes", "I want to sell my office", "actually I'm looking to buy an office"])
    assert st.agent_type == "requirement" and st.memory.get("transaction_type") == "buy"


def test_owner_says_they_have_no_property():
    st, r = converse(["yes", "i have a warehouse", "i dont have property"])
    assert "looking for commercial space" in r[2].reply and st.memory.pending_slot == "role"
    st, r = converse(["yes", "i have a warehouse", "i dont have property", "I am looking for one"])
    assert st.agent_type == "requirement" and st.memory.get("property_category") == "warehouse"


def test_known_contact_type_never_switches_role():
    st, r = converse(["yes", "I'm looking for retail space"], contact_type="property_owner")
    assert st.agent_type == "inventory"


# ---------- third real session: contradictions, typos, negation, two cities ----------
from app.intelligence.entity_extractor import extract  # noqa: E402


def test_new_cities_are_known():
    assert extract("office in mangalore").cities == ["Mangaluru"]
    assert extract("shop in Tumakuru").cities == ["Tumakuru"]
    assert extract("warehouse in Doha").cities == ["Doha"]


def test_typos_after_place_words_are_corrected_and_marked_inferred():
    e = extract("office in Bnagalore")
    assert e.cities == ["Bengaluru"] and e.city_inferred is True
    assert extract("office near whitefeld").locality == "Whitefield"


def test_no_false_place_from_ordinary_words():
    for t in ["I had lunch in the garden", "what is in purple", "in general we need space"]:
        assert extract(t).cities == [], t


@pytest.mark.parametrize("text,neg,pos", [
    ("I'm not leasing now", "lease", None), ("I don't want to buy", "buy", None),
    ("not looking to buy, I want to lease", "buy", "lease"), ("I want to lease", None, "lease")])
def test_negated_transactions_never_count_as_positive(text, neg, pos):
    e = extract(text)
    assert e.negated_transaction == neg and e.transaction_type == pos


def test_two_cities_are_asked_not_guessed():
    st, r = converse(["yes", "I need an office to lease", "right now I live in bangalore but I want it in mangalore"])
    assert "more than one city" in r[2].reply and "Bengaluru" in r[2].reply and "Mangaluru" in r[2].reply
    assert not st.memory.has("city")
    st, r = converse(["yes", "I need an office to lease", "I live in bangalore but want it in mangalore", "mangalore"])
    assert st.memory.get("city") == "Mangaluru"


def test_city_already_known_is_not_overwritten_by_passing_mention():
    st, _ = converse(["yes", "I need an office in Mysuru", "my head office is in Bangalore and Mumbai"])
    assert st.memory.get("city") == "Mysuru"


def test_negation_retracts_an_earlier_answer_and_keeps_audit_trail():
    st, r = converse(["yes", "I need an office to lease", "actually I'm not leasing now"])
    assert not st.memory.has("transaction_type") and "removed that" in r[2].reply
    assert "lease, or to buy" in r[2].reply
    assert st.memory.flags["retracted"][0]["value"] == "lease"


def test_lend_means_offering_space():
    from app.agents.orchestrator import select_agent
    assert select_agent("i want to lend it for rent") == "inventory"
    assert select_agent("I want to let out my shop") == "inventory"


def test_second_contradiction_asks_instead_of_ping_ponging():
    st, r = converse(["yes", "i have a shop", "I'm looking for a shop", "i have a shop again"])
    assert st.agent_type == "requirement" and st.memory.flags["agent_switches"] == 1
    assert r[3].reply.startswith("Just to be sure, is your business looking at expansion")
    assert st.memory.pending_slot == "role"


@pytest.mark.parametrize("text", ["your frustrating me", "I'm frustrated", "you are annoying", "I am angry"])
def test_frustration_is_recognised(text):
    _, r = converse(["yes", text])
    assert r[1].intent == "upset" and "apologize" in r[1].reply


# ---------- fourth real session + Login Realty knowledge base ----------
def test_opening_names_the_company():
    from app.agents.orchestrator import Orchestrator, SessionState
    assert "calling on behalf of Login Realty" in Orchestrator().opening_message(SessionState())


@pytest.mark.parametrize("q", ["where are you located", "from which company your talking",
                               "i want to know where are you from without that how can i say personal details"])
def test_the_exact_company_questions_that_failed_are_now_answered(q):
    _, r = converse(["yes", q])
    assert r[1].domain == "company" and "don't have that information" not in r[1].reply
    assert "Login Realty" in r[1].reply or "Ashok Nagar" in r[1].reply


def test_identity_question_names_the_company():
    _, r = converse(["hello who are you"])
    assert "AI assistant" in r[0].reply and "Login Realty" in r[0].reply


@pytest.mark.parametrize("word", ["where", "why", "what", "when", "which", "who", "how"])
def test_bare_question_words_are_never_stored_as_answers(word):
    st, r = converse(["yes", "I have a warehouse available", word])
    assert not any(f.value == word.title() or f.value == word for f in st.memory.facts.values())
    assert "more simply" in r[2].reply


def test_lending_means_leasing_out():
    st, _ = converse(["yes", "yeah i have some retail space", "im lending it in mangalore"])
    assert st.agent_type == "inventory" and st.memory.get("transaction_type") == "lease"
    assert st.memory.get("city") == "Mangaluru"


@pytest.mark.parametrize("text", ["im having breakfast now", "I'm having my lunch", "we are eating dinner"])
def test_busy_eating_is_a_callback_not_a_misunderstanding(text):
    st, r = converse(["yes", text])
    assert r[1].intent == "callback_request" and "convenient time" in r[1].reply


def test_did_you_have_breakfast_is_still_redirected():
    _, r = converse(["yes", "Did you had breakfast"])
    assert "commercial real estate" in r[1].reply


@pytest.mark.parametrize("area", ["Outer Ring Road", "Brigade Road", "Yeshwanthpur", "Hoodi", "ITPL", "JP Nagar", "Ashok Nagar"])
def test_all_documented_bengaluru_locations_are_recognised(area):
    e = extract(f"I need an office in {area}")
    assert e.locality is not None and e.cities == ["Bengaluru"], area


def test_guardrails_accept_the_verified_company_answers():
    from app.intelligence.company_knowledge import CompanyKnowledge
    from app.intelligence.response_guardrails import validate_response
    kb = CompanyKnowledge()
    for q in ["What services do you offer?", "do you charge brokerage", "How can I contact your company?",
              "which areas do you cover", "What does your company do?", "who is the founder"]:
        assert validate_response(kb.answer(q), domain="company").ok, q


def test_business_content_after_a_callback_offer_means_carry_on():
    st, r = converse(["YEah im having my breakfast", "yeah, i have some retail space"])
    assert st.status == "active" and st.agent_type == "inventory"
    assert st.memory.get("property_category") == "retail" and "lease or for sale" in r[1].reply
    assert not st.memory.flags.get("callback_requested")


@pytest.mark.parametrize("reply", ["yes", "now is fine", "go ahead", "I'm free now"])
def test_customer_can_say_now_is_fine_after_a_callback_offer(reply):
    st, r = converse(["I'm having my breakfast", reply])
    assert st.status == "active" and "call you then" not in r[1].reply


@pytest.mark.parametrize("when", ["tomorrow at 5 pm", "after lunch", "in the evening", "next week"])
def test_a_real_time_after_a_callback_offer_schedules_it(when):
    st, r = converse(["I'm having my breakfast", when])
    assert st.status == "callback_scheduled" and st.memory.get("callback_time") == when


# ---------- fifth session: questions must never act as answers ----------
@pytest.mark.parametrize("q", ["What is the best mobile phone to buy?", "Can you help me buy a residential apartment?",
                               "Can you recommend a good restaurant in Bangalore?", "Can you help me book a flight ticket?"])
def test_unrelated_questions_are_redirected_and_change_nothing(q):
    st, r = converse(["yes", "I need an office to lease", "Bengaluru", q])
    assert r[3].reply.startswith(REDIRECT)
    assert st.memory.get("transaction_type") == "lease" and st.memory.get("city") == "Bengaluru"


def test_commercial_words_still_win_over_off_topic_words():
    _, r = converse(["I need restaurant space for lease in Whitefield"], opening=False)
    assert not r[0].reply.startswith(REDIRECT)


def test_question_about_a_place_is_not_stored_as_an_answer():
    st, r = converse(["yes", "I have a warehouse available", "Is Whitefield suitable for IT companies?"])
    assert not st.memory.has("locality") and "don't have that information confirmed" in r[2].reply


def test_short_place_answer_with_question_mark_is_still_an_answer():
    st, _ = converse(["yes", "I need an office to lease", "Whitefield?"])
    assert st.memory.get("locality") == "Whitefield"


def test_price_question_is_never_answered_with_a_number():
    st, r = converse(["yes", "What is the exact rental price of an office in Whitefield?"])
    assert "can't confirm rents, prices or availability" in r[1].reply
    st, r = converse(["yes", "I need an office to lease", "How much is the rent in Whitefield?"])
    assert "can't confirm rents, prices or availability" in r[2].reply


def test_site_visit_is_noted_and_no_date_is_promised():
    st, r = converse(["yes", "I need an office to lease", "Can you arrange a site visit tomorrow?"])
    assert st.memory.get("site_visit_interest") is True and st.memory.get("site_visit_preference")
    assert "can't confirm a date or time" in r[2].reply and not r[2].guardrail_violations


def test_property_questions_answered_from_the_document_even_with_typos():
    _, r = converse(["yes", "what are the propertiees youll lend"])
    assert r[1].domain == "company" and "coworking spaces" in r[1].reply


def test_headcount_is_kept_and_the_area_question_acknowledges_it():
    st, r = converse(["yes", "We need an office for 100 employees in Bangalore.", "lease", "Whitefield"])
    assert st.memory.get("headcount") == 100
    assert "100 people" in r[3].reply and "estimate" in r[3].reply


def test_customer_can_ask_the_team_to_estimate_area():
    st, r = converse(["yes", "We need an office for 100 employees in Bangalore to lease", "Whitefield", "please estimate"])
    assert "come back to that" not in r[3].reply and "area" not in st.memory.facts


@pytest.mark.parametrize("script_text", ["ನಮಗೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ 100 ಉದ್ಯೋಗಿಗಳಿಗೆ ಆಫೀಸ್ ಬೇಕು.", "मुझे बेंगलुरु में ऑफिस चाहिए"])
def test_unsupported_language_gets_an_honest_notice_not_a_misread(script_text):
    st, r = converse(["yes", script_text])
    assert "not able to continue in" in r[1].reply and "English" in r[1].reply and st.status == "active"


@pytest.mark.parametrize("text", ["ನನಗೆ ಮತ್ತೆ ಕರೆ ಮಾಡಬೇಡಿ.", "मुझे दोबारा कॉल मत करना।", "call mat karo"])
def test_opt_out_works_in_kannada_and_hindi_before_full_language_support(text):
    st, r = converse(["yes", text])
    assert r[1].opt_out and st.status == "opted_out"


def test_mixed_script_message_with_real_content_is_held_then_used():
    st, r = converse(["yes", "Sir, ನಮಗೆ Whitefield ನಲ್ಲಿ office space ಬೇಕು"])
    # role unclear: ask which side they are on, keep the message
    assert "expansion or new commercial space" in r[1].reply or "do you have some to offer" in r[1].reply
    st, _ = converse(["yes", "Sir, ನಮಗೆ Whitefield ನಲ್ಲಿ office space ಬೇಕು", "I am looking"])
    assert st.memory.get("property_category") == "office" and st.memory.get("locality") == "Whitefield"


def test_corrections_read_naturally():
    st, r = converse(["yes", "I need an office to lease", "actually I want to buy an office"])
    assert "Updated the transaction to buy (earlier you said lease)" in r[2].reply or "to to" not in r[2].reply
    assert "to to" not in r[2].reply


def test_broker_commission_question_still_reaches_the_broker_agent():
    st, r = converse(["yes", "I am a broker", "what commission will you pay me?"])
    assert "can't confirm commission" in r[2].reply
