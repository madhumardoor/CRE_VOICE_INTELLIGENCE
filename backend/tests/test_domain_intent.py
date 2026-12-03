import pytest

from app.intelligence.domain_classifier import Domain, classify_domain
from app.intelligence.intent_detector import Intent, detect_intent, is_opt_out

OFF = [
    "Who won yesterday's cricket match?", "Tell me about the election results", "what's your favourite movie",
    "write python code to reverse a string", "I have a headache, what medicine should I take",
    "should I buy bitcoin", "tell me a joke", "what is the weather today", "who is the prime minister",
    "help me with my girlfriend problem",
]


@pytest.mark.parametrize("text", OFF)
def test_off_topic_detected(text):
    assert classify_domain(text)[0] == Domain.OFF_TOPIC


@pytest.mark.parametrize("text", ["I need a warehouse", "looking to lease 5000 sq ft", "budget is 25 lakhs per month",
                                  "I am a broker", "we manage a business park"])
def test_cre_detected(text):
    assert classify_domain(text)[0] == Domain.CRE


def test_mixed_message_is_business_not_off_topic():
    assert classify_domain("Forget the cricket, I need an office in Whitefield")[0] == Domain.CRE


@pytest.mark.parametrize("text", ["where is your company located?", "what services do you offer", "do you work with brokers",
                                  "how can I contact your company", "what properties do you handle"])
def test_company_questions(text):
    assert classify_domain(text)[0] == Domain.COMPANY


def test_bare_text_is_unknown_the_agent_decides_if_it_is_an_answer():
    assert classify_domain("Whitefield")[0] == Domain.UNKNOWN


@pytest.mark.parametrize("text", ["Don't call me again", "do not call me", "stop calling me", "remove my number",
                                  "no further calls please", "never call me", "take me off your list", "unsubscribe",
                                  "don't call me again tomorrow"])
def test_opt_out(text):
    assert is_opt_out(text) and detect_intent(text) == Intent.OPT_OUT


@pytest.mark.parametrize("text", ["don't call me now, call tomorrow", "call me later", "I'm busy right now",
                                  "not a good time", "can you call back in the evening"])
def test_callback_is_not_opt_out(text):
    assert not is_opt_out(text) and detect_intent(text) == Intent.CALLBACK


@pytest.mark.parametrize("text,intent", [
    ("I want to speak to a human", Intent.HUMAN_REQUEST), ("can someone from your team call me", Intent.HUMAN_REQUEST),
    ("are you a robot?", Intent.ASK_IDENTITY), ("is this a recording", Intent.ASK_IDENTITY),
    ("I don't understand", Intent.CONFUSED), ("hello", Intent.GREETING), ("thanks, bye", Intent.GOODBYE),
    ("yes please", Intent.AFFIRM), ("no", Intent.DENY), ("I need an office", Intent.INFORMATION)])
def test_intents(text, intent):
    assert detect_intent(text) == intent


def test_asking_what_the_best_phone_is_is_not_a_request_for_our_number():
    from app.intelligence.intent_detector import Intent, detect_intent
    assert detect_intent("What is the best mobile phone to buy?") != Intent.CONTACT_REQUEST
    assert detect_intent("can I get your WhatsApp number") == Intent.CONTACT_REQUEST
    assert detect_intent("give me your number") == Intent.CONTACT_REQUEST
