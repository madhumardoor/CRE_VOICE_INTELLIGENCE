"""Code, not the model, decides opt-outs, human requests and stop requests; the rules engine answers clear
messages instantly; and facts the model invents are reverted."""
import pytest

from app.agents.orchestrator import SessionState, TurnResult
from app.agents.safety_guard import HardRulesFirst, is_non_latin, needs_hard_rule


class _Model:
    """Stands in for the model-driven orchestrator. Records calls; can 'extract' facts like a model would."""
    kb = None

    def __init__(self, fields=None, reply="model reply", engine="llm"):
        self.calls, self.fields, self.reply, self.engine = 0, fields or {}, reply, engine

    def handle(self, st, text):
        self.calls += 1
        for k, v in self.fields.items():
            st.memory.set(k, v)
        return TurnResult(reply=self.reply, intent="information", domain="cre", agent_type=st.agent_type,
                          status=st.status, ended=False, engine=self.engine)


class Guarded(HardRulesFirst, _Model):
    pass


def fresh(pending="property_category", agent="requirement"):
    st = SessionState(agent_type=agent)
    st.memory.pending_slot = pending
    st.memory.flags["_history"] = [{"role": "assistant", "content": "opening"}]
    return st


# ---------------- layer 1: hard rules ----------------
@pytest.mark.parametrize("text", [
    "Don't call me again", "please stop calling me", "remove my number", "leave me alone", "dont call me again",
    "ನನಗೆ ಮತ್ತೆ ಕರೆ ಮಾಡಬೇಡಿ.", "मुझे दोबारा कॉल मत करना।", "call mat karo"])
def test_opt_out_never_reaches_the_model(text):
    g, st = Guarded(), fresh()
    r = g.handle(st, text)
    assert g.calls == 0 and r.opt_out and r.status == "opted_out" and r.engine == "rules" and st.memory.flags["opted_out"]


@pytest.mark.parametrize("text", ["I want to speak to a human", "connect me to a real person", "someone from your team please"])
def test_human_request_never_reaches_the_model(text):
    g, st = Guarded(), fresh()
    r = g.handle(st, text)
    assert g.calls == 0 and r.status == "escalated" and r.escalation_requested


@pytest.mark.parametrize("text", ["stop this", "not interested", "end the call"])
def test_stop_request_never_reaches_the_model(text):
    g, st = Guarded(), fresh()
    assert g.handle(st, text).status == "ended_by_customer" and g.calls == 0


def test_finished_sessions_are_not_reopened_by_the_guard():
    g, st = Guarded(), fresh()
    st.status = "opted_out"
    g.handle(st, "don't call me again")
    assert g.calls == 1  # left to the inner engine's own 'conversation ended' handling


# ---------------- layer 2: rules first ----------------
@pytest.mark.parametrize("text,pending,key,value", [
    ("retail", "property_category", "property_category", "retail"),
    ("I want to lease", "transaction_type", "transaction_type", "lease"),
    ("Whitefield", "locality", "locality", "Whitefield"),
])
def test_clear_answers_are_handled_instantly_without_the_model(text, pending, key, value):
    g, st = Guarded(), fresh(pending)
    r = g.handle(st, text)
    assert g.calls == 0 and r.engine == "rules" and st.memory.get(key) == value
    assert st.memory.flags["_history"][-2:] == [{"role": "user", "content": text},
                                                {"role": "assistant", "content": r.reply}]


@pytest.mark.parametrize("text", ["how are you", "where is your company located?", "Who won the cricket match?", "hello who are you"])
def test_chat_company_and_off_topic_are_handled_by_the_rules(text):
    g = Guarded()
    r = g.handle(fresh(), text)
    assert g.calls == 0 and r.engine == "rules"


@pytest.mark.parametrize("text", ["okay now next steps", "hmm what about that thing", "blah blah blah"])
def test_messages_the_rules_cannot_understand_go_to_the_model_and_leave_state_untouched(text):
    g, st = Guarded(), fresh("transaction_type")
    r = g.handle(st, text)
    assert g.calls == 1 and r.engine == "llm"
    assert "noprog" not in st.memory.flags and st.memory.asked == {}  # the rules trial did not leak into real state


def test_an_unrelated_question_gets_the_fast_rules_redirect():
    g = Guarded()
    r = g.handle(fresh("transaction_type"), "why are you going")
    assert g.calls == 0 and r.engine == "rules" and "commercial real estate" in r.reply


@pytest.mark.parametrize("text", ["ನಮಗೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಆಫೀಸ್ ಬೇಕು", "मुझे ऑफिस चाहिए", "Sir, ನಮಗೆ Whitefield ನಲ್ಲಿ office space ಬೇಕು"])
def test_kannada_and_hindi_always_go_to_the_model(text):
    g = Guarded()
    g.handle(fresh(), text)
    assert g.calls == 1 and is_non_latin(text)


def test_rules_first_can_be_switched_off():
    g = Guarded()
    g.rules_first = False
    g.handle(fresh(), "retail")
    assert g.calls == 1


def test_ordinary_messages_are_not_hard_rules():
    for t in ["I need an office in Whitefield", "call me tomorrow at 5", "don't call me now, call later", "Hello"]:
        assert not needs_hard_rule(t)


# ---------------- layer 3: grounding ----------------
def test_model_invented_office_is_reverted_and_the_reply_replaced():
    g = Guarded(fields={"property_category": "office", "city": "Mangaluru"}, reply="Lovely, an office in Mangaluru.")
    g.rules_first = False
    st = fresh()
    r = g.handle(st, "i want spcae in mangalore")
    assert not st.memory.has("property_category")  # "space" is not "office"
    assert st.memory.get("city") == "Mangaluru"    # but the city really was stated
    assert "Lovely, an office in Mangaluru" not in r.reply and r.reply.startswith("Sorry, I want to be sure")
    assert "type of commercial property" in r.reply
    assert "ungrounded_fact:property_category" in r.guardrail_violations
    last = st.memory.flags["_history"][-1] if st.memory.flags["_history"] else {}
    assert "Lovely" not in str(last)


def test_stated_facts_are_kept():
    g = Guarded(fields={"property_category": "office", "transaction_type": "lease", "city": "Mangaluru"}, reply="Noted.")
    g.rules_first = False
    st = fresh()
    r = g.handle(st, "I need an office on rent in Mangalore")
    assert r.reply == "Noted." and not r.guardrail_violations
    assert st.memory.get("property_category") == "office" and st.memory.get("transaction_type") == "lease"


def test_an_earlier_correct_value_survives_a_wrong_model_update():
    g = Guarded(fields={"city": "Pune"}, reply="Updated.")
    g.rules_first = False
    st = fresh()
    st.memory.set("city", "Mangaluru")
    g.handle(st, "okay go on")
    assert st.memory.get("city") == "Mangaluru"


def test_grounding_does_not_judge_kannada_or_hindi_text():
    g = Guarded(fields={"property_category": "office"}, reply="ಸರಿ")
    st = fresh()
    r = g.handle(st, "ನಮಗೆ ಆಫೀಸ್ ಬೇಕು")
    assert st.memory.get("property_category") == "office" and r.reply == "ಸರಿ"  # trusted until Phase 3 dictionaries exist


def test_rules_engine_replies_are_not_grounding_checked():
    g = Guarded(fields={"property_category": "office"}, reply="x", engine="rules")
    g.rules_first = False
    st = fresh()
    g.handle(st, "okay go on")
    assert st.memory.get("property_category") == "office"
