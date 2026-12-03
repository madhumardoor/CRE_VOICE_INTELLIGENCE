"""OpenAIBrain against OpenAI-compatible hosts (Groq etc.) and the rules-engine fixes seen in real CLI calls.
No network: the `openai` module is replaced by a fake."""
import json
import sys
import types

import pytest

from app.agents.orchestrator import Orchestrator, SessionState
from app.engines.llm.brain import OpenAIBrain


class HttpErr(Exception):
    def __init__(self, code, text=""):
        super().__init__(f"HTTP {code} {text}".strip())
        self.status_code = code


def _msg(content=None, tool=None):
    calls = [types.SimpleNamespace(function=types.SimpleNamespace(name="respond", arguments=json.dumps(tool)))] if tool else None
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content, tool_calls=calls))])


@pytest.fixture
def fake_openai(monkeypatch):
    def install(behaviour):
        calls = []

        class Completions:
            def create(self, **kw):
                calls.append(kw)
                return behaviour(kw)

        class OpenAI:
            def __init__(self, **kw):
                calls.append(("init", kw))
                self.chat = types.SimpleNamespace(completions=Completions())

        monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
        return calls
    return install


def test_base_url_is_passed_and_tool_call_mode_used(fake_openai):
    calls = fake_openai(lambda kw: _msg(tool={"reply": "hi"}))
    b = OpenAIBrain("k", "llama-3.3-70b-versatile", base_url="https://api.groq.com/openai/v1")
    assert b.respond("sys", [{"role": "user", "content": "x"}]) == {"reply": "hi"}
    assert calls[0][1]["base_url"] == "https://api.groq.com/openai/v1"
    assert "tools" in calls[1] and not b._json_mode


def test_empty_base_url_means_openai_default(fake_openai):
    calls = fake_openai(lambda kw: _msg(tool={"reply": "a"}))
    OpenAIBrain("k", "gpt-4o-mini")
    assert calls[0][1]["base_url"] is None


def test_host_rejecting_forced_tool_choice_switches_to_json_mode_and_stays(fake_openai):
    def behaviour(kw):
        if "tools" in kw:
            raise HttpErr(400)
        return _msg(content='```json\n{"reply": "hello"}\n```')
    calls = fake_openai(behaviour)
    b = OpenAIBrain("k", "m", base_url="https://x/v1")
    assert b.respond("sys", []) == {"reply": "hello"} and b._json_mode
    n = len(calls)
    b.respond("sys", [])
    assert len(calls) == n + 1 and "tools" not in calls[-1] and calls[-1]["response_format"] == {"type": "json_object"}


def test_host_ignoring_tools_and_answering_in_text_switches_to_json_mode(fake_openai):
    fake_openai(lambda kw: _msg(content='{"reply": "plain"}'))
    b = OpenAIBrain("k", "m")
    assert b.respond("sys", []) == {"reply": "plain"} and b._json_mode


def test_real_failures_are_not_swallowed_so_the_rules_fallback_runs(fake_openai):
    def boom(kw):
        raise HttpErr(401)
    fake_openai(boom)
    with pytest.raises(HttpErr):
        OpenAIBrain("k", "m").respond("s", [])


def test_factory_passes_base_url(fake_openai):
    from app.agents.factory import build_orchestrator
    from app.core.config import Settings

    calls = fake_openai(lambda kw: _msg(tool={"reply": "a"}))
    s = Settings(llm_provider="openai", openai_api_key="k", openai_base_url="https://api.groq.com/openai/v1",
                 openai_model="llama-3.3-70b-versatile", _env_file=None)
    o = build_orchestrator(s)
    assert o.brain.model == "llama-3.3-70b-versatile"
    assert calls[0][1]["base_url"] == "https://api.groq.com/openai/v1"


# ---------- rules engine, from a real CLI transcript ----------
def _call(*texts, name=None, company=None):
    o, st = Orchestrator(), SessionState()
    if name:
        st.memory.flags["callee_name"] = name
    if company:
        st.memory.flags["callee_company"] = company
    o.opening_message(st)
    return o, st, [o.handle(st, t) for t in texts]


def test_expansion_is_recognised_as_a_requirement_with_the_locality():
    _, st, out = _call("yes", "expansion in mg road")
    assert st.agent_type == "requirement"
    assert st.memory.get("locality") == "MG Road"
    assert "expansion or new commercial space" not in out[-1].reply


def test_yes_to_the_either_or_question_does_not_repeat_it():
    _, _, out = _call("yes", "had breakfast", "yes", "yes")
    assert out[-2].reply != out[1].reply and out[-1].reply != out[-2].reply


def test_bare_number_answers_the_rent_question():
    _, st, out = _call("yes", "i have space", "retail", "lease", "mg road", "cowoza", "2000", "60000")
    assert st.memory.get("asking_amount")["value"] == 60000
    assert "didn't quite catch" not in out[-1].reply


def test_name_and_company_from_the_call_are_never_asked_again():
    _, st, out = _call("yes", "i have space", "retail", "lease", "mg road", "cowoza", "2000", "60000", "per month",
                       "month end", "owner", name="Rahul Shetty", company="Prime Spaces")
    replies = " ".join(r.reply for r in out)
    assert "May I have your name" not in replies and "Which organisation" not in replies
    assert st.memory.get("contact_name") == "Rahul" and st.memory.get("organization") == "Prime Spaces"


# ---------- second real transcript ----------
@pytest.mark.parametrize("text", ["next month end", "next month last", "month end", "end of this month"])
def test_month_end_phrases_are_timelines(text):
    from app.intelligence.entity_extractor import extract
    from app.intelligence.text_normalizer import normalize_chat
    assert extract(normalize_chat(text), timeline_pending=True).timeline is not None


@pytest.mark.parametrize("text,value", [("40000 per month", 40000), ("40k a month", 40000), ("rent is 85000 monthly", 85000)])
def test_amount_with_a_period_but_no_currency_is_money(text, value):
    from app.intelligence.entity_extractor import extract
    ex = extract(text)
    assert ex.money and ex.money["value"] == value and ex.money["period"] == "month"


def test_small_numbers_with_a_period_are_not_money():
    from app.intelligence.entity_extractor import extract
    assert extract("3 per month").money is None


def test_property_type_typo_is_understood():
    from app.intelligence.entity_extractor import extract
    assert extract("warehluse").property_category == "warehouse"


def test_summary_has_no_double_full_stop_and_model_replies_are_joined_with_punctuation():
    from app.agents.llm_orchestrator import _join
    _, _, out = _call("yes", "i need a warehouse in whitefield", "lease", "50000", "40000 per month", "next month end", "yes")
    assert ".." not in out[-1].reply
    assert _join("I'm an AI, so I'm always ready", "Is it lease or buy?") == "I'm an AI, so I'm always ready. Is it lease or buy?"
    assert _join("Fine!", "Next?") == "Fine! Next?"


# ---------- third real transcript ----------
@pytest.mark.parametrize("typo", ["whatsapp", "whatsappp", "watsapp", "whatsap"])
def test_whatsapp_request_asks_the_same_number_question_even_with_typos(typo):
    _, st, out = _call("yes", "i have space", "office", "lease", "bangalore", "whitefield", f"can i get your {typo} number")
    assert "same as the one you're calling from" in out[-1].reply
    assert st.memory.flags.get("_whatsapp_pending")


def test_plain_number_request_does_not_trap_the_next_answer():
    _, st, out = _call("yes", "i have space", "office", "lease", "bangalore", "whitefield", "can i get your number", "no")
    assert not st.memory.flags.get("_whatsapp_pending")
    assert "Please share your WhatsApp number" not in out[-1].reply
    assert out[-2].reply.count("?") == 1  # one question, not two


def test_same_whatsapp_answer_does_not_double_the_closing_question():
    _, _, out = _call("yes", "i have space", "office", "lease", "bangalore", "whitefield", "send me details on whatsapp",
                      "same number")
    assert out[-1].reply.count("?") == 1


def test_facts_said_earlier_in_the_call_are_not_reverted_as_ungrounded():
    from app.agents.factory import GuardedLLMOrchestrator
    seq = iter([
        {"reply": "Nice. Is it for lease or sale?", "intent": "information", "topic": "cre", "role": "owner",
         "fields": {"property_category": "office", "city": "Bengaluru", "locality": "Koramangala"}},
        {"reply": "Thanks. Is it for lease or sale?", "intent": "information", "topic": "cre", "role": "owner",
         "fields": {"transaction_type": "lease"}},
    ])

    class Brain:
        name = "fake"
        def respond(self, system, messages):
            return next(seq)

    o = GuardedLLMOrchestrator(Brain(), rules_first=False)
    st = SessionState()
    o.opening_message(st)
    o.handle(st, "its an managed office space in koramangala")
    r = o.handle(st, "i want to rent it out")
    assert "grounding_reverted" not in r.note and not any("ungrounded" in v for v in r.guardrail_violations)
    assert st.memory.get("property_category") == "office"


def test_a_description_is_not_stored_as_the_property_name():
    from app.agents.llm_orchestrator import LLMOrchestrator
    from app.agents.orchestrator import AGENTS
    o = LLMOrchestrator(None)
    st = SessionState(agent_type="inventory")
    agent = AGENTS["inventory"]
    LLMOrchestrator._store(agent, st.memory, agent.slot("property_name"), "managed office space")
    assert not st.memory.has("property_name")
    LLMOrchestrator._store(agent, st.memory, agent.slot("property_name"), "Cowoza")
    assert st.memory.get("property_name") == "Cowoza"


def test_voice_test_page_is_served_without_a_key():
    from fastapi.testclient import TestClient
    from app.main import app
    r = TestClient(app).get("/voice-test")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/api/v1/conversations" in r.text and "X-API-Key" in r.text


# ---------- backup model (Ollama first, Groq as backup) ----------
class _Brain:
    def __init__(self, name, behaviour):
        self.name, self.model, self.timeout, self.calls, self._b = name, name + "-m", 5, 0, behaviour

    def respond(self, system, messages):
        self.calls += 1
        return self._b()


def _boom():
    raise TimeoutError("timed out")


def test_backup_answers_when_the_primary_fails_and_primary_is_skipped_during_cooldown():
    from app.engines.llm.brain import FallbackBrain
    primary, backup = _Brain("ollama", _boom), _Brain("groq", lambda: {"reply": "from groq"})
    fb = FallbackBrain(primary, backup, cooldown=60)
    assert fb.respond("s", []) == {"reply": "from groq"} and fb.last_used == "groq"
    assert fb.respond("s", []) == {"reply": "from groq"}
    assert primary.calls == 1 and backup.calls == 2  # second turn did not wait on the failing primary again


def test_primary_is_retried_after_the_cooldown():
    from app.engines.llm.brain import FallbackBrain
    state = {"ok": False}
    primary = _Brain("ollama", lambda: {"reply": "local"} if state["ok"] else _boom())
    fb = FallbackBrain(primary, _Brain("groq", lambda: {"reply": "groq"}), cooldown=0)
    assert fb.respond("s", []) == {"reply": "groq"}
    state["ok"] = True
    assert fb.respond("s", []) == {"reply": "local"} and fb.last_used == "ollama"


def test_backup_is_untouched_while_the_primary_works():
    from app.engines.llm.brain import FallbackBrain
    backup = _Brain("groq", lambda: {"reply": "groq"})
    fb = FallbackBrain(_Brain("ollama", lambda: {"reply": "local"}), backup)
    assert fb.respond("s", []) == {"reply": "local"} and backup.calls == 0


def test_if_both_fail_the_error_propagates_so_the_rules_engine_answers():
    from app.engines.llm.brain import FallbackBrain
    fb = FallbackBrain(_Brain("ollama", _boom), _Brain("groq", _boom))
    with pytest.raises(TimeoutError):
        fb.respond("s", [])


def test_fallback_brain_forwards_model_timeout_and_primary_extras():
    from app.engines.llm.brain import FallbackBrain
    primary, backup = _Brain("ollama", _boom), _Brain("groq", _boom)
    primary.warm_up = lambda: (True, "ok")
    fb = FallbackBrain(primary, backup)
    assert fb.model == "ollama-m" and fb.name == "ollama" and fb.warm_up() == (True, "ok")
    fb.timeout = 300
    assert primary.timeout == backup.timeout == 300


def test_factory_wires_ollama_with_groq_backup(fake_openai):
    from app.agents.factory import build_orchestrator
    from app.core.config import Settings
    from app.engines.llm.brain import FallbackBrain, OllamaBrain, OpenAIBrain

    fake_openai(lambda kw: _msg(tool={"reply": "a"}))
    s = Settings(llm_provider="ollama", llm_fallback_provider="openai", openai_api_key="k",
                 openai_base_url="https://api.groq.com/openai/v1", openai_model="llama-3.3-70b-versatile",
                 turn_deadline_seconds=45, _env_file=None)
    brain = build_orchestrator(s).brain
    assert isinstance(brain, FallbackBrain) and isinstance(brain.primary, OllamaBrain) and isinstance(brain.backup, OpenAIBrain)
    assert brain.primary.timeout == 6  # the local model only gets a short window before Groq takes over
    assert brain.backup.model == "llama-3.3-70b-versatile"


def test_factory_without_backup_key_keeps_plain_ollama():
    from app.agents.factory import build_orchestrator
    from app.core.config import Settings
    from app.engines.llm.brain import OllamaBrain

    s = Settings(llm_provider="ollama", llm_fallback_provider="openai", openai_api_key="", _env_file=None)
    assert isinstance(build_orchestrator(s).brain, OllamaBrain)


# ---------- fourth real transcript (browser voice test) ----------
@pytest.mark.parametrize("text", ["i do have", "we do have", "i also have", "i have"])
def test_i_do_have_means_the_caller_has_space_to_offer(text):
    _, st, _ = _call("yes", text)
    assert st.agent_type == "inventory"


def test_property_type_without_a_side_is_not_answered_with_the_same_question():
    _, st, out = _call("yes", "retail space")
    assert out[-1].reply != out[0].reply and "retail" in out[-1].reply.lower()
    _, st, out = _call("yes", "retail space", "i have it")
    assert st.agent_type == "inventory" and st.memory.get("property_category") == "retail"


def test_voice_page_has_a_voice_picker():
    from fastapi.testclient import TestClient
    from app.main import app
    html = TestClient(app).get("/voice-test").text
    assert 'id="voice"' in html and 'id="testVoice"' in html


# ---------- romanised Kannada / Hindi in the rules engine; language picker on the page ----------
@pytest.mark.parametrize("text,agent", [("nange beku", "requirement"), ("mujhe office chahiye", "requirement"),
                                        ("mere paas office hai", "inventory"), ("nanna hattira ide", "inventory")])
def test_common_romanised_kannada_and_hindi_pick_the_right_role(text, agent):
    _, st, _ = _call("yes", text)
    assert st.agent_type == agent


def test_kannada_how_are_you_is_a_courtesy_not_an_unknown_message():
    _, _, out = _call("yes", "hegidhira")
    assert out[-1].reply.startswith("I'm doing well")


def test_voice_page_has_a_language_picker_for_kannada_and_hindi():
    from fastapi.testclient import TestClient
    from app.main import app
    html = TestClient(app).get("/voice-test").text
    assert 'id="lang"' in html and "kn-IN" in html and "hi-IN" in html


def test_voice_page_has_a_speed_control_and_reads_each_reply_in_its_own_script():
    from fastapi.testclient import TestClient
    from app.main import app
    html = TestClient(app).get("/voice-test").text
    assert 'id="rate"' in html and "scriptOf(text)" in html


# ---------- fifth transcript: a passing mention is not a correction ----------
def test_a_passing_mention_of_another_property_type_does_not_overwrite_the_answer():
    _, st, out = _call("yes", "i have space", "coworking space", "lease",
                       "i have multiple branches i will share you all the details in office")
    assert st.memory.get("property_category") == "coworking"
    assert "Updated property type" not in out[-1].reply


@pytest.mark.parametrize("fix", ["actually it is a warehouse", "warehouse", "sorry i meant the warehouse not the coworking space"])
def test_real_corrections_still_replace_the_property_type(fix):
    _, st, out = _call("yes", "i have space", "coworking space", "lease", fix)
    assert st.memory.get("property_category") == "warehouse"


def test_check_llm_gives_a_specific_fix_for_each_failure():
    from scripts.check_llm import _hint

    class E(Exception):
        def __init__(self, code=None):
            super().__init__("x")
            self.status_code = code

    assert "key was rejected" in _hint("openai", E(401))
    assert "openai/gpt-oss-120b" in _hint("openai", E(404))
    assert "Rate limit" in _hint("openai", E(429))
    assert "Ollama is not reachable" in _hint("ollama", type("ConnectError", (Exception,), {})("refused"))


def test_reasoning_effort_is_sent_and_token_budget_raised(fake_openai):
    calls = fake_openai(lambda kw: _msg(tool={"reply": "hi"}))
    b = OpenAIBrain("k", "openai/gpt-oss-120b", base_url="https://api.groq.com/openai/v1", reasoning_effort="low")
    b.respond("sys", [])
    assert calls[-1]["extra_body"] == {"reasoning_effort": "low"} and calls[-1]["max_completion_tokens"] >= 1500


def test_reasoning_effort_not_sent_when_empty(fake_openai):
    calls = fake_openai(lambda kw: _msg(tool={"reply": "hi"}))
    OpenAIBrain("k", "gpt-4o-mini").respond("sys", [])
    assert "extra_body" not in calls[-1]


def test_host_rejecting_reasoning_effort_drops_it_and_still_answers(fake_openai):
    def behaviour(kw):
        if "extra_body" in kw:
            raise HttpErr(400, "unknown parameter: reasoning_effort")
        return _msg(tool={"reply": "ok"})
    fake_openai(behaviour)
    b = OpenAIBrain("k", "m", reasoning_effort="low")
    assert b.respond("sys", []) == {"reply": "ok"} and b.reasoning_effort == "" and not b._json_mode
