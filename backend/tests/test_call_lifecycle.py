"""Calls with silent, unreachable and hanging-up people, and the fixed 'how did you get my number' answer."""
from app.agents.call_handling import SILENCE_END, plan_next_action
from app.agents.llm_orchestrator import REPEAT_ESCAPE, LLMOrchestrator
from app.agents.orchestrator import Orchestrator, SessionState
from tests.test_llm_orchestrator import FakeBrain, turn


def _started(orch=None):
    orch = orch or Orchestrator()
    st = SessionState()
    orch.opening_message(st)
    return orch, st


def test_silence_checks_in_twice_then_ends_politely_as_no_response():
    orch, st = _started()
    assert "hear me" in orch.on_silence(st).reply and st.status == "active"
    assert orch.on_silence(st).status == "active"
    r = orch.on_silence(st)
    assert r.reply == SILENCE_END and st.status == "no_response" and r.ended


def test_speech_between_silences_resets_the_silence_count():
    orch, st = _started()
    orch.on_silence(st)
    orch.handle(st, "yes")
    assert "hear me" in orch.on_silence(st).reply  # counted from one again, not ended


def test_hangup_ends_the_call_and_never_overwrites_an_opt_out():
    orch, st = _started()
    assert orch.on_call_event(st, "hangup") == "hung_up" and st.memory.flags["hung_up_after_turn"] == 0
    orch2, st2 = _started()
    orch2.handle(st2, "don't call me again")
    assert st2.status == "opted_out"
    assert orch2.on_call_event(st2, "hangup") == "opted_out"


def test_unknown_call_event_is_rejected():
    import pytest
    orch, st = _started()
    with pytest.raises(ValueError):
        orch.on_call_event(st, "exploded")


def test_voicemail_gets_a_short_message_with_no_property_pitch():
    orch, st = _started()
    r = orch.handle(st, "please leave a message after the beep")
    assert st.status == "voicemail" and "AI assistant" in r.reply and "office" not in r.reply.lower()


def test_next_action_never_retries_opt_outs_and_limits_attempts():
    assert not plan_next_action("opted_out").retry
    assert plan_next_action("no_response", attempt=1).retry
    assert not plan_next_action("no_response", attempt=3).retry
    assert plan_next_action("hung_up", attempt=1, has_facts=False).retry
    assert not plan_next_action("hung_up", attempt=2, has_facts=False).retry
    assert not plan_next_action("hung_up", attempt=1, has_facts=True).retry  # they shared details: team decides


def test_how_did_you_get_my_number_is_a_fixed_answer_and_never_reaches_the_model():
    brain = FakeBrain()  # any model call would raise (no queued turns)
    orch = LLMOrchestrator(brain)
    st = SessionState()
    orch.opening_message(st)
    r = orch.handle(st, "how did u get my number")
    assert "don't have details on where the number came from" in r.reply and "team can tell" not in r.reply
    assert brain.calls == []
    r2 = orch.handle(st, "my question is how did you get my number")
    assert st.status == "closed_politely" and r2.ended


def test_a_repeated_model_reply_is_replaced_by_an_offer_instead_of_looping():
    same = "We help companies find offices or warehouses. Does that sound familiar?"
    orch = LLMOrchestrator(FakeBrain(turn(same), turn(same)))
    st = SessionState()
    orch.opening_message(st)
    orch.handle(st, "what is this")
    assert orch.handle(st, "so what").reply == REPEAT_ESCAPE


def test_a_reply_without_a_question_gets_one_so_the_call_does_not_stall():
    orch = LLMOrchestrator(FakeBrain(turn("We help companies find offices or warehouses when they grow.")))
    st = SessionState()
    orch.opening_message(st)
    assert orch.handle(st, "what is this").reply.endswith("?")


def test_yes_or_hello_to_the_opening_is_answered_instantly_without_the_model():
    from app.agents.factory import GuardedLLMOrchestrator
    brain = FakeBrain()  # a model call would raise
    orch = GuardedLLMOrchestrator(brain)
    st = SessionState()
    orch.opening_message(st)
    r = orch.handle(st, "hello")
    assert brain.calls == [] and r.note == "fast_path" and r.reply.endswith("?")


def test_model_wait_is_capped_by_the_turn_deadline():
    from app.agents.factory import build_orchestrator
    from app.core.config import Settings
    o = build_orchestrator(Settings(llm_provider="ollama", _env_file=None))
    assert o.brain.timeout == 8.0


def test_after_two_model_failures_the_rest_of_the_call_uses_instant_rules():
    brain = FakeBrain(TimeoutError("slow"), TimeoutError("slow"))  # a third model call would raise IndexError
    orch = LLMOrchestrator(brain)
    st = SessionState()
    orch.opening_message(st)
    orch.handle(st, "I have a shop to lease")
    orch.handle(st, "retail")
    r = orch.handle(st, "Bangalore")
    assert len(brain.calls) == 2 and r.note == "model_unavailable" and r.engine == "rules"


def test_real_transcript_locality_with_city_and_bare_area_number_are_captured():
    orch = Orchestrator()
    st = SessionState()
    orch.opening_message(st)
    for msg in ("hello", "i have space to rent it out", "retail", "Bangalore", "adugodi", "cowoza", "2000"):
        orch.handle(st, msg)
    m = st.memory
    assert m.get("locality") == "Adugodi" and m.get("property_name").lower() == "cowoza"
    assert m.get("available_area") == {"value": 2000, "unit": "sqft"}


def test_locality_typed_with_the_city_keeps_only_the_locality():
    orch = Orchestrator()
    st = SessionState()
    orch.opening_message(st)
    for msg in ("hello", "i have space to rent it out", "retail", "Bangalore", "Adugodi Bangalore"):
        orch.handle(st, msg)
    assert st.memory.get("locality") == "Adugodi"
