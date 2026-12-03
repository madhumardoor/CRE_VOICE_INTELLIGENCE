"""LLM conversation brain, tested offline with a scripted fake: no network, no API key."""
from app.agents.llm_orchestrator import LLMOrchestrator
from app.agents.orchestrator import SessionState
from app.engines.llm.brain import ConversationBrain
from app.intelligence.company_knowledge import CompanyKnowledge
from tests.helpers import BLANK_KB


class FakeBrain(ConversationBrain):
    """Returns queued turns; records every (system, messages) it was called with."""
    def __init__(self, *turns):
        self.turns, self.calls = list(turns), []

    def respond(self, system, messages):
        self.calls.append((system, messages))
        t = self.turns.pop(0)
        if isinstance(t, Exception):
            raise t
        return t


def turn(reply, **kw):
    base = {"reply": reply, "intent": "information", "topic": "cre", "role": "unknown", "action": "continue"}
    return {**base, **kw}


def start(*turns, kb=None):
    brain = FakeBrain(*turns)
    orch = LLMOrchestrator(brain, kb=kb)
    st = SessionState()
    orch.opening_message(st)
    return orch, st, brain


def test_reply_comes_from_llm_and_fields_are_merged():
    orch, st, _ = start(turn("Lovely, an office in Mangaluru. About how much space is it?", role="owner",
                             fields={"property_category": "office", "transaction_type": "lease", "city": "Mangalore"}))
    r = orch.handle(st, "I have an office to lease near Mangalore")
    assert r.engine == "llm" and r.reply.startswith("Lovely")
    assert st.agent_type == "inventory"
    m = st.memory
    assert (m.get("property_category"), m.get("transaction_type"), m.get("city")) == ("office", "lease", "Mangaluru")
    assert m.pending_slot  # bookkeeping points at the next missing detail


def test_invalid_and_disallowed_fields_are_ignored():
    orch, st, _ = start(turn("Got it.", role="seeker", fields={
        "transaction_type": "sell",              # not allowed for a seeker
        "property_category": "residential",      # not a commercial category
        "area": {"value": -5, "unit": "sqft"},   # nonsense
        "amount": {"value": "abc"},
        "building_grade": "Z", "site_visit_interest": "yes",  # string is not a bool
        "city": "Bangalore", "contact_name": "Ravi\x00 K"}))
    orch.handle(st, "hello")
    m = st.memory
    assert not any(m.has(k) for k in ("transaction_type", "property_category", "area", "budget",
                                      "building_grade", "site_visit_interest"))
    assert m.get("city") == "Bengaluru" and m.get("contact_name") == "Ravi K"


def test_structured_area_and_money_are_stored_in_existing_shapes():
    orch, st, _ = start(turn("Noted.", role="seeker", fields={
        "property_category": "office", "transaction_type": "lease", "city": "Bangalore",
        "area": {"value": 5000, "unit": "sq ft"},
        "amount": {"value": 2500000, "currency": "inr", "period": "month", "basis": "total"},
        "timeline": {"kind": "within", "value": 3, "unit": "month"}}))
    orch.handle(st, "5000 sq ft office on lease in Bangalore, 25 lakh a month, within 3 months")
    m = st.memory
    assert m.get("area") == {"value": 5000.0, "unit": "sqft"}
    assert m.get("budget")["currency"] == "INR" and m.get("budget")["period"] == "month"
    assert m.get("timeline") == {"value": 3, "unit": "months", "kind": "within"}
    from app.agents.orchestrator import AGENTS
    out = AGENTS["requirement"].structured(m).model_dump()  # downstream structured output still builds
    assert out["area"]["value"] == 5000.0 and out["property_requirement"]["city"] == "Bengaluru"


def test_fields_before_role_is_known_are_held_then_applied():
    orch, st, _ = start(
        turn("Nice. Are you looking for space, or do you have some to offer?", role="unknown", fields={"city": "Pune"}),
        turn("Great, what kind of property is it?", role="owner"))
    orch.handle(st, "I'm in Pune")
    assert st.agent_type is None and not st.memory.has("city")
    orch.handle(st, "I own a building")
    assert st.agent_type == "inventory" and st.memory.get("city") == "Pune"


def test_role_switch_keeps_shared_facts_and_is_rate_limited():
    orch, st, _ = start(
        turn("ok", role="owner", fields={"city": "Mangalore", "transaction_type": "lease"}),
        turn("ok", role="seeker", fields={"property_category": "office"}),
        turn("ok", role="owner"), turn("ok", role="seeker"), turn("ok", role="owner"))
    orch.handle(st, "a")
    assert st.agent_type == "inventory"
    orch.handle(st, "b")
    assert st.agent_type == "requirement" and st.memory.get("city") == "Mangaluru"
    orch.handle(st, "c"); orch.handle(st, "d")
    switches = st.memory.flags["agent_switches"]
    orch.handle(st, "e")
    assert st.memory.flags["agent_switches"] == switches == 3  # capped, so no ping-pong


def test_opt_out_and_human_request_never_reach_the_llm():
    orch, st, brain = start(turn("should not be used"))
    r = orch.handle(st, "Please stop calling me, remove my number")
    assert r.opt_out and r.status == "opted_out" and r.engine == "rules"
    assert brain.calls == []
    orch, st, brain = start(turn("should not be used"))
    r = orch.handle(st, "I want to speak to a human")
    assert r.status == "escalated" and brain.calls == []


def test_llm_flagged_opt_out_is_honoured():
    orch, st, _ = start(turn("Of course.", action="opt_out", intent="opt_out"))
    r = orch.handle(st, "kindly lose my details from your list")
    assert r.opt_out and st.status == "opted_out" and "will not be contacted" in r.reply


def test_guardrail_replaces_a_reply_claiming_to_be_human():
    orch, st, _ = start(turn("I'm a real human, and I guarantee this space is definitely available."))
    r = orch.handle(st, "are you a person?")
    assert "claims_to_be_human" in r.guardrail_violations and "human" not in r.reply.lower()


def test_off_topic_reply_that_leaks_the_topic_becomes_a_redirect():
    orch, st, _ = start(turn("Sure! The cricket score is 250 for 3.", topic="off_topic"))
    r = orch.handle(st, "Tell me today's cricket score")
    assert r.domain == "off_topic" and "cricket" not in r.reply.lower() and "Sure" not in r.reply
    assert r.reply.startswith("Sorry, I can only help with commercial property.") and r.reply.endswith("?")


def test_llm_failure_falls_back_to_rules_and_conversation_continues():
    orch, st, brain = start(RuntimeError("network down"), turn("Back online. What city?", role="seeker"))
    r1 = orch.handle(st, "I need an office")
    assert r1.engine == "rules" and r1.reply and st.memory.flags["llm_errors"] == 1
    r2 = orch.handle(st, "in Pune")
    assert r2.engine == "llm"


def test_malformed_brain_output_falls_back():
    orch, st, _ = start({"intent": "information"})  # no reply
    assert orch.handle(st, "hello").engine == "rules"


def test_no_brain_means_pure_rules_engine():
    orch = LLMOrchestrator(None)
    st = SessionState()
    orch.opening_message(st)
    assert orch.handle(st, "hello").engine == "rules"


def test_callback_requires_a_time_and_then_ends_the_call():
    orch, st, _ = start(
        turn("No problem, when should we call you back?", intent="callback_request", action="callback_scheduled"),
        turn("Perfect, we'll call at 11. Goodbye!", action="callback_scheduled", fields={"callback_time": "11 am"}))
    r1 = orch.handle(st, "I'm having breakfast")
    assert r1.status == "active" and not r1.ended  # model claimed scheduled but gave no time
    r2 = orch.handle(st, "call me at 11")
    assert r2.status == "callback_scheduled" and r2.ended and st.memory.get("callback_time") == "11 am"


def test_end_conversation_status_depends_on_what_was_captured():
    orch, st, _ = start(turn("Bye!", action="end_conversation", intent="goodbye"))
    assert orch.handle(st, "bye").status == "ended_early"
    orch, st, _ = start(turn("ok", role="seeker", fields={"city": "Pune"}),
                        turn("Thanks, goodbye!", action="end_conversation", intent="goodbye"))
    orch.handle(st, "office in Pune")
    assert orch.handle(st, "that's all").status == "completed"


def test_prompt_carries_kb_state_and_history_alternates():
    orch, st, brain = start(turn("a", role="seeker", fields={"city": "Pune"}), turn("b"))
    orch.handle(st, "need space in Pune")
    orch.handle(st, "what do you do?")
    system, msgs = brain.calls[1]
    assert "Login Realty" in system and "Commercial Office Leasing" in system
    assert "NOT CONFIRMED" in system and "works_with_brokers" in system  # null in the KB
    assert "city: Pune" in system and "Still required" in system
    roles = [m["role"] for m in msgs]
    assert roles[0] == "user" and roles[-1] == "user"
    assert all(a != b for a, b in zip(roles, roles[1:]))  # strict alternation


def test_blank_kb_tells_the_model_not_to_state_company_facts():
    orch, st, brain = start(turn("ok"), kb=CompanyKnowledge(BLANK_KB))
    orch.handle(st, "hi")
    assert "do not state any company facts" in brain.calls[0][0]


def test_urgent_issue_is_flagged_in_code_not_just_by_the_model():
    orch, st, brain = start(turn("I'm flagging this to the team right now.", role="manager"))
    r = orch.handle(st, "There is a fire in our building, urgent")
    assert r.escalation_requested and "URGENT" in brain.calls[0][0]


def test_language_is_recorded_and_garbage_language_ignored():
    orch, st, _ = start(turn("ನಮಸ್ಕಾರ ಸರ್, ಹೇಗಿದ್ದೀರಿ?", language="kn"), turn("ok", language="<script>"))
    orch.handle(st, "ನಮಸ್ಕಾರ")
    assert st.memory.language == "kn"
    orch.handle(st, "hello")
    assert st.memory.language == "kn"


def test_state_survives_serialisation_like_the_database_session_does():
    from app.intelligence.conversation_memory import ConversationMemory
    orch, st, brain = start(turn("a", role="owner", fields={"city": "Hosur"}), turn("b"))
    orch.handle(st, "I have a warehouse in Hosur")
    st2 = SessionState(memory=ConversationMemory.model_validate(st.memory.model_dump(mode="json")),
                       agent_type=st.agent_type)
    orch.handle(st2, "it is 20000 sqft")
    assert st2.memory.get("city") == "Hosur" and len(brain.calls[1][1]) == 5  # synthetic user, opening, user, reply, new user


# ---------- provider adapters and factory (fake SDK clients, no network) ----------
import json
from types import SimpleNamespace as NS


def test_openai_brain_sends_forced_function_call_and_parses_arguments():
    from app.engines.llm.brain import OpenAIBrain
    seen = {}

    def create(**kw):
        seen.update(kw)
        call = NS(function=NS(name="respond", arguments=json.dumps({"reply": "Hi!", "intent": "greeting"})))
        return NS(choices=[NS(message=NS(tool_calls=[call]))])

    brain = OpenAIBrain("sk-test", "gpt-4o-mini")
    brain._client = NS(chat=NS(completions=NS(create=create)))
    out = brain.respond("SYS", [{"role": "user", "content": "hello"}])
    assert out["reply"] == "Hi!"
    assert seen["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen["tool_choice"]["function"]["name"] == "respond"
    assert seen["tools"][0]["function"]["parameters"]["required"][0] == "reply"


def test_openai_brain_without_tool_call_raises_so_rules_fallback_runs():
    import pytest
    from app.engines.llm.brain import OpenAIBrain
    brain = OpenAIBrain("sk-test", "gpt-4o-mini")
    brain._client = NS(chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=NS(tool_calls=None))]))))
    with pytest.raises(ValueError):
        brain.respond("s", [{"role": "user", "content": "x"}])


def test_factory_picks_provider_and_degrades_to_rules_without_a_key():
    from app.agents.factory import build_orchestrator
    from app.agents.orchestrator import Orchestrator
    from app.core.config import Settings
    o = build_orchestrator(Settings(llm_provider="openai", openai_api_key="sk-x", _env_file=None))
    assert isinstance(o, LLMOrchestrator) and o.brain.name == "openai"
    o = build_orchestrator(Settings(llm_provider="anthropic", anthropic_api_key="k", _env_file=None))
    assert isinstance(o, LLMOrchestrator) and o.brain.name == "anthropic"
    for s in (Settings(llm_provider="openai", openai_api_key="", _env_file=None),
              Settings(llm_provider="mock", _env_file=None)):
        o = build_orchestrator(s)
        assert type(o) is Orchestrator
    assert type(build_orchestrator(Settings(llm_provider="openai", openai_api_key="sk-x", _env_file=None),
                                   force_rules=True)) is Orchestrator


# ---------- Ollama (local) ----------
def test_parse_json_object_tolerates_fences_and_prose():
    from app.engines.llm.brain import parse_json_object
    assert parse_json_object('{"reply": "a"}') == {"reply": "a"}
    assert parse_json_object('Sure!\n```json\n{"reply": "x {y} \\" z", "n": {"k": 1}}\n```\nDone') == \
        {"reply": 'x {y} " z', "n": {"k": 1}}
    import pytest
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_ollama_brain_sets_context_window_json_schema_and_parses():
    from app.engines.llm.brain import OllamaBrain
    seen = []
    brain = OllamaBrain("http://localhost:11434/", "qwen2.5:7b", num_ctx=8192)
    brain._post = lambda payload: (seen.append(payload), {"message": {"content": '{"reply": "Hello!"}'}})[1]
    out = brain.respond("SYS", [{"role": "user", "content": "hi"}])
    p = seen[0]
    assert out == {"reply": "Hello!"} and brain.url == "http://localhost:11434/api/chat"
    assert p["options"]["num_ctx"] == 8192 and p["stream"] is False
    assert isinstance(p["format"], dict) and "OUTPUT FORMAT" in p["messages"][0]["content"]


def test_ollama_old_server_rejecting_schema_falls_back_to_plain_json_mode():
    import httpx
    from app.engines.llm.brain import OllamaBrain
    brain, formats = OllamaBrain("http://x", "m"), []

    def post(payload):
        formats.append(payload["format"])
        if isinstance(payload["format"], dict):
            raise httpx.HTTPStatusError("400", request=None, response=NS(status_code=400))
        return {"message": {"content": '{"reply": "ok"}'}}

    brain._post = post
    assert brain.respond("s", [{"role": "user", "content": "x"}]) == {"reply": "ok"}
    assert formats[1] == "json" and brain._schema_ok is False
    brain.respond("s", [{"role": "user", "content": "x"}])
    assert formats[2] == "json"  # remembered: no repeated failed attempt


def test_factory_builds_ollama_without_any_api_key():
    from app.agents.factory import build_orchestrator
    from app.core.config import Settings
    o = build_orchestrator(Settings(llm_provider="ollama", _env_file=None))
    assert isinstance(o, LLMOrchestrator) and o.brain.name == "ollama" and o.brain.num_ctx == 8192


def test_echoed_reply_falls_back_to_rules():
    orch, st, _ = start(turn("ನಮಗೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಆಫೀಸ್ ಬೇಕು"))
    assert orch.handle(st, "ನಮಗೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಆಫೀಸ್ ಬೇಕು!").engine == "rules"


def test_off_topic_refusal_is_steered_back_with_the_pending_question():
    orch, st, _ = start(turn("That's outside what I can help with.", topic="off_topic"),
                        turn("Sorry, can't help with that. What do you need?", topic="off_topic"))
    r = orch.handle(st, "how can i book train ticket")
    assert r.reply.startswith("That's outside") and "expansion or new commercial space" in r.reply
    assert orch.handle(st, "best phone?").reply.count("?") == 1  # already asks a question: nothing appended


def test_prompt_is_compact_and_keeps_confirmed_facts_only():
    orch, st, brain = start(turn("ok"))
    orch.handle(st, "hi")
    system = brain.calls[0][0]
    assert len(system) < 12200 and '"keywords"' not in system
    assert "zero brokerage" in system and "+91 82776 72275" in system


def test_ollama_warm_up_reports_missing_model_and_unreachable_server(monkeypatch):
    import httpx
    from app.engines.llm.brain import OllamaBrain
    brain = OllamaBrain("http://localhost:11434", "llama3.1:8b")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: NS(status_code=404, text="not found"))
    ok, msg = brain.warm_up()
    assert not ok and "ollama pull llama3.1:8b" in msg

    def boom(*a, **k):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "post", boom)
    ok, msg = brain.warm_up()
    assert not ok and "Cannot reach Ollama" in msg
    monkeypatch.setattr(httpx, "post", lambda *a, **k: NS(status_code=200, text=""))
    assert brain.warm_up() == (True, "ready")


# ---------- human phone style ----------
def test_humanize_strips_chatbot_openers_and_trims_rambling():
    from app.agents.llm_orchestrator import humanize
    assert humanize("Certainly! Which cities do you cover?") == "Which cities do you cover?"
    assert humanize("Thank you for sharing that information. Which city?") == "Which city?"
    assert humanize("Absolutely.") == "Absolutely."  # never blank out a reply
    assert humanize("Got it. Of course we can look at that.") == "Got it. Of course we can look at that."
    long = ("Bengaluru is a big market. " * 12) + "We do many things. And which cities do you mostly cover?"
    out = humanize(long)
    assert out.endswith("which cities do you mostly cover?") and len(out.split()) < len(long.split())


def test_broker_call_has_its_own_opener_and_script_and_never_discusses_commission():
    brain = FakeBrain(turn("Cool. Which cities do you mostly cover?", role="broker",
                           fields={"brokerage_company": "Prime Spaces"}))
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type="broker")
    opening = orch.opening_message(st)
    assert "AI assistant" in opening and "broker" not in opening.lower() and "minute" in opening
    r = orch.handle(st, "yes go ahead, I'm with Prime Spaces")
    system = brain.calls[0][0]
    assert "THEY WORK IN PROPERTY SERVICES" in system and "Never discuss or promise commission" in system
    assert "NEVER say" in system and "Certainly" in system  # style guide with banned phrases
    assert st.memory.get("brokerage_company") == "Prime Spaces" and r.engine == "llm"


def test_reply_is_humanized_before_it_is_sent():
    orch, st, _ = start(turn("Certainly! Great, and which cities do you work in?", role="broker"))
    assert orch.handle(st, "hi").reply == "Great, and which cities do you work in?"


def test_broker_script_handles_wrong_person_pressure_and_the_why_did_you_call_question():
    brain = FakeBrain(turn("Sorry about that.", role="broker"))
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type="broker")
    orch.opening_message(st)
    orch.handle(st, "im not broker")
    system = brain.calls[0][0]
    assert "Wrong person, or no commercial property at all" in system
    assert 'never say "we can still chat"' in system
    assert "Never ask what THEY want from us" in system
    assert "Keep the call moving" in system


def test_small_talk_without_a_question_is_steered_back_to_the_call():
    orch, st, _ = start(turn("Doing well, thanks.", topic="small_talk", intent="greeting"))
    r = orch.handle(st, "How are you")
    assert r.reply.startswith("Doing well, thanks.") and "commercial space" in r.reply  # role still unknown


def test_small_talk_in_a_broker_call_steers_back_to_the_next_broker_question():
    brain = FakeBrain(turn("All good, thanks.", topic="small_talk", role="broker"))
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type="broker")
    orch.opening_message(st)
    r = orch.handle(st, "how are you")
    assert r.reply.startswith("All good, thanks.") and r.reply.endswith("?") and len(r.reply.split()) > 5


def test_small_talk_that_already_asks_something_is_left_alone_and_goodbyes_are_not_steered():
    orch, st, _ = start(turn("Doing well! Is now an okay time?", topic="small_talk"),
                        turn("No problem, take care.", topic="small_talk", action="end_conversation", intent="goodbye"))
    assert orch.handle(st, "how are you").reply == "Doing well! Is now an okay time?"
    assert orch.handle(st, "i dont want to discuss").reply == "No problem, take care."


def test_rules_first_defaults_to_off_and_is_a_real_setting():
    from app.agents.factory import build_orchestrator
    from app.core.config import Settings
    assert Settings(_env_file=None).cre_rules_first is False
    o = build_orchestrator(Settings(llm_provider="ollama", _env_file=None))
    assert o.rules_first is False
    o = build_orchestrator(Settings(llm_provider="ollama", cre_rules_first=True, _env_file=None))
    assert o.rules_first is True


def test_every_call_gets_the_outbound_playbook_and_each_role_only_its_own_block():
    from app.agents.orchestrator import AGENTS
    from app.intelligence.company_knowledge import CompanyKnowledge
    from app.intelligence.conversation_memory import ConversationMemory
    kb, mem = CompanyKnowledge(), ConversationMemory()
    unknown = build = None
    from app.intelligence.conversation_prompt import build_system_prompt as build
    unknown = build(kb, None, mem)
    assert "THIS IS AN OUTBOUND CALL" in unknown and "THEY NEED SPACE" not in unknown
    marks = {"requirement": "THEY NEED SPACE", "inventory": "THEY HAVE SPACE",
             "management": "THEY MANAGE PROPERTY", "broker": "THEY WORK IN PROPERTY SERVICES"}
    for role, mark in marks.items():
        p = build(kb, AGENTS[role], mem)
        assert "THIS IS AN OUTBOUND CALL" in p and mark in p
        assert not any(m in p for r, m in marks.items() if r != role)


def test_opener_matches_who_we_know_we_are_calling_and_defaults_when_unknown():
    for role, phrase in (("requirement", "find commercial space"), ("inventory", "owners of commercial property"),
                         ("management", "manage commercial properties"), ("broker", "work in commercial property")):
        st = SessionState(agent_type=role)
        msg = LLMOrchestrator(FakeBrain()).opening_message(st)
        assert "AI assistant" in msg and phrase in msg and msg.endswith("Do you have a minute?")
    st = SessionState()
    msg = LLMOrchestrator(FakeBrain()).opening_message(st)
    assert "AI assistant" in msg and "convenient time" in msg  # unknown contact: spec wording


def test_not_a_broker_in_a_broker_call_can_move_to_owner_and_the_prompt_changes():
    orch, st, brain = start(turn("Sorry about that. Do you own or manage any commercial space?", role="unknown"),
                            turn("Nice, where is it?", role="owner"), turn("ok"))
    st.agent_type = "broker"
    orch.handle(st, "im not broker")
    orch.handle(st, "I have a shop")
    assert st.agent_type == "inventory"
    orch.handle(st, "in Hosur")
    assert "THEY HAVE SPACE" in brain.calls[2][0] and "THEY WORK IN PROPERTY SERVICES" not in brain.calls[2][0]


def test_tighten_aside_keeps_one_sentence_and_a_closing_question():
    from app.agents.llm_orchestrator import tighten_aside
    assert tighten_aside("Doing well, thanks. I love the weather today. Is now a good time?") == \
        "Doing well, thanks. Is now a good time?"
    assert tighten_aside("Fair question. Long tangent here. More tangent.") == "Fair question."
    assert tighten_aside("Is now okay?") == "Is now okay?"


def test_small_talk_tangent_is_cut_down_to_one_line_and_a_question():
    orch, st, _ = start(turn("I'm good! Weather is lovely in Bangalore today, how is yours? Anyway.",
                             topic="small_talk", role="broker"))
    r = orch.handle(st, "how are you")
    assert "weather" not in r.reply.lower() and r.reply.startswith("I'm good!")


def test_named_lead_is_greeted_by_first_name_and_never_asked_for_their_name():
    brain = FakeBrain(turn("Great. Which cities do you work in?", role="broker"))
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type="broker")
    st.memory.flags["callee_name"] = "Mr. Rahul Shetty"
    opening = orch.opening_message(st)
    assert opening.startswith("Hi Rahul, this is an AI assistant calling from") and "Shetty" not in opening
    orch.handle(st, "yes go ahead")
    system = brain.calls[0][0]
    assert "You are calling Mr. Rahul Shetty" in system and "not Mr. Rahul Shetty" in system
    assert st.memory.get("contact_name") == "Rahul" and st.memory.facts["contact_name"].source == "crm"


def test_named_lead_with_unknown_role_gets_a_short_purpose_opener():
    st = SessionState()
    st.memory.flags["callee_name"] = "Priya"
    msg = LLMOrchestrator(FakeBrain()).opening_message(st)
    assert msg.startswith("Hi Priya, this is an AI assistant") and "commercial property" in msg and msg.endswith("minute?")


def test_correcting_the_name_replaces_the_crm_name_and_keeps_history():
    orch, st, _ = start(turn("Sorry about that. Is Rahul around?", role="broker"),
                        turn("Got it, Anil. Which cities do you cover?", role="broker", fields={"contact_name": "Anil"}))
    st.agent_type = "broker"; st.memory.flags["callee_name"] = "Rahul"
    orch.handle(st, "I'm not Rahul")
    assert st.memory.get("contact_name") == "Rahul"
    orch.handle(st, "This is Anil, I handle properties")
    assert st.memory.get("contact_name") == "Anil"
    assert st.memory.facts["contact_name"].history[0]["value"] == "Rahul"


def test_prompt_demands_a_no_chitchat_work_call():
    orch, st, brain = start(turn("ok"))
    orch.handle(st, "hi")
    assert "No chit-chat" in brain.calls[0][0] and "never comment on weather" in brain.calls[0][0]


def test_turn_results_carry_latency_and_the_reason_for_a_fallback():
    orch, st, _ = start(RuntimeError("boom"), turn("ok", role="seeker"))
    r1 = orch.handle(st, "I need an office")
    assert r1.engine == "rules" and r1.note.startswith("llm_error:RuntimeError") and r1.latency_ms >= 0
    assert orch.handle(st, "in Pune").note == ""
    orch, st, _ = start(turn("never used"))
    assert orch.handle(st, "please stop calling me").note == "hard_rule"


def test_prompt_follows_company_name_then_category_and_never_names_a_number_source():
    orch, st, brain = start(turn("Nice to meet you. Looking for office space, or do you have space to lease out?",
                                 role="unknown", fields={"organization": "Acme Corp"}), turn("ok"))
    orch.handle(st, "yes go ahead")
    first = brain.calls[0][0]
    assert "expansion or a new workspace" in first and "co-working, managed or serviced offices" in first
    orch.handle(st, "we are Acme Corp")
    second = brain.calls[1][0]
    assert "Their company: Acme Corp" in second and "Next, ask whether they are looking at expansion" in second
    assert "never to be named, guessed or invented" in first and "Never say the team can tell them" in first


def test_unnamed_opener_introduces_the_company_and_keeps_the_time_question():
    msg = LLMOrchestrator(FakeBrain()).opening_message(SessionState())
    assert msg.startswith("Hello, I'm an AI assistant calling on behalf of Login Realty. We help businesses and owners")
    assert msg.endswith("Is this a convenient time to speak?")


def test_operator_with_space_becomes_an_inventory_conversation_with_company_kept():
    orch, st, _ = start(turn("Got it. Where is the space?", role="unknown", fields={"organization": "WorkNest"}),
                        turn("Nice. Where is it?", role="owner", fields={"property_category": "coworking"}))
    orch.handle(st, "we are WorkNest")
    orch.handle(st, "we run coworking spaces and have seats to lease")
    assert st.agent_type == "inventory" and st.memory.get("organization") == "WorkNest"
    assert st.memory.get("property_category") == "coworking"


def test_opening_uses_name_and_company_from_the_call_and_never_says_the_label():
    st = SessionState(agent_type="broker")
    st.memory.flags.update(callee_name="Mr. Suresh Rao", callee_company="Prime Spaces")
    msg = LLMOrchestrator(FakeBrain()).opening_message(st)
    assert msg.startswith("Hi Suresh from Prime Spaces") and "broker" not in msg.lower()


def test_company_from_the_call_is_never_asked_again_and_prompt_hides_the_label():
    brain = FakeBrain(turn("Which cities do you cover?", role="broker"))
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type="broker")
    st.memory.flags["callee_company"] = "Prime Spaces"
    orch.opening_message(st)
    orch.handle(st, "yes go ahead")
    assert st.memory.get("brokerage_company") == "Prime Spaces"
    system = brain.calls[0][0]
    assert "never say this label aloud" in system and "Prime Spaces" in system and "Never announce a category" in system


def test_denying_the_guessed_role_drops_it_instead_of_repeating_the_label():
    orch, st, brain = start(turn("No worries. Do you deal with commercial space in any way?", role="unknown", intent="deny"),
                            turn("Nice. Where is it?", role="owner"))
    st.agent_type = "broker"
    st.memory.flags["role_assumed"] = True
    r = orch.handle(st, "im not broker")
    assert st.agent_type is None and "broker" not in r.reply.lower()
    orch.handle(st, "I have a shop")
    assert st.agent_type == "inventory"


def test_warm_up_loads_the_model_with_the_same_context_size_as_real_turns(monkeypatch):
    import httpx
    from app.engines.llm.brain import OllamaBrain
    seen = {}
    monkeypatch.setattr(httpx, "post", lambda url, json=None, **k: seen.update(json) or NS(status_code=200, text=""))
    OllamaBrain("http://localhost:11434", "llama3.1:8b", num_ctx=8192).warm_up()
    assert seen["options"]["num_ctx"] == 8192  # a different ctx makes Ollama reload the model on turn 1


def test_unsure_caller_gets_an_explanation_not_the_same_question_again():
    from app.agents.orchestrator import Orchestrator
    orch, st = Orchestrator(), SessionState()
    orch.opening_message(st)
    orch.handle(st, "yes")
    r = orch.handle(st, "no idea")
    assert "let me put it simply" in r.reply and r.reply.count("?") == 1


def test_prompt_tells_the_model_to_explain_and_talk_casually():
    from app.intelligence.company_knowledge import CompanyKnowledge
    from app.intelligence.conversation_memory import ConversationMemory
    from app.intelligence.conversation_prompt import build_system_prompt
    p = build_system_prompt(CompanyKnowledge(), None, ConversationMemory())
    assert "do NOT repeat your question" in p and "contractions" in p


def test_the_word_broker_is_never_put_in_the_callers_ear_unless_they_said_it_first():
    from app.agents.llm_orchestrator import scrub_labels
    assert scrub_labels("Are you a broker? Which brokerage?", "yes go ahead") == "Are you an agent? Which company?"
    assert scrub_labels("Brokers like you are busy.", "hello") == "Agents like you are busy."
    assert scrub_labels("Which brokerage are you with?", "I am a broker") == "Which brokerage are you with?"  # their word


def test_role_prompt_itself_avoids_the_word_so_the_model_has_nothing_to_echo():
    from app.agents.orchestrator import AGENTS
    from app.intelligence.company_knowledge import CompanyKnowledge
    from app.intelligence.conversation_memory import ConversationMemory
    from app.intelligence.conversation_prompt import ROLE_BLOCKS
    assert "broker" not in ROLE_BLOCKS["broker"].lower()


def test_a_reply_that_announces_the_category_is_cleaned_before_it_is_spoken():
    orch, st, _ = start(turn("Got it. Are you a broker? Which brokerage are you with?", role="broker"))
    st.agent_type = "broker"
    r = orch.handle(st, "yes go ahead")
    assert "broker" not in r.reply.lower()
