"""Conversation orchestrator (Phase 2). One call to `handle` is one caller turn.

Order of decisions, strictly in this order:
  1. opt-out            stop at once, flag do-not-contact (works even after the chat ended)
  2. ended / identity   identify as an AI when asked; nothing after the end
  3. human / urgent / callback / confused / goodbye
  4. confirmation       yes/no to the read-back
  5. domain gate        off-topic is redirected, company questions use verified knowledge only
  6. business turn      pick the agent, merge facts, ask the next question or confirm

The rules above build a `draft`. The LLM provider may rephrase it; the result is validated
by response_guardrails and replaced by the draft (or a safe fallback) if it fails."""
import logging
import re
from dataclasses import dataclass, field

from app.intelligence.agents import AGENTS, BaseAgent
from app.intelligence.company_knowledge import UNKNOWN, CompanyKnowledge
from app.intelligence.domain_classifier import Domain, classify_domain
from app.intelligence.entity_extractor import Extraction, default_currency_for_city, extract
from app.intelligence.human_escalation import HUMAN_REPLY, URGENT_NOTE, is_urgent
from app.intelligence.intent_detector import Intent, detect_intent, time_hint
from app.intelligence.llm_provider import LLMProvider, LLMRequest, MockLLM
from app.intelligence.memory import ConversationState
from app.intelligence.prompts import build_system_prompt
from app.intelligence.response_guardrails import REDIRECT, SAFE_FALLBACK, validate_response
from app.intelligence.routing import (COMMISSION_RX, CONTACT_TYPE_ROLE, detect_broker_focus,
                                      detect_role)

log = logging.getLogger("cre.orchestrator")

ROLE_QUESTION = ("Are you looking for a property, or do you have one to lease or sell? "
                 "You can also tell me if you are a broker or an investor.")
ENDED_REPLY = "This conversation has ended. Please start a new one if you need anything else."
HUMAN_OFFER = "If you would like, I can arrange for someone from our team to contact you."
COMMISSION_NOTE = ("Commission and partnership terms are discussed directly by our team, "
                   "so I can't commit to any figure.")
SKIP_RX = re.compile(r"\b(not sure|don'?t know|do not know|no idea|haven'?t decided|undecided|flexible|"
                     r"open to (anything|options)|depends|not decided|can'?t say|skip|pass|rather not|prefer not|"
                     r"no thanks|not now)\b", re.I)
_LEAD_IN = re.compile(r"^\s*(it'?s|its|it is|call me|i'?m|i am|this is|my name is|name'?s)\s+", re.I)
_WORD_NO_NAME = {"yes", "no", "ok", "okay", "sure", "none", "nothing", "skip", "later", "hello", "hi", "thanks"}


@dataclass
class TurnResult:
    reply: str
    events: list[dict] = field(default_factory=list)
    result: dict | None = None
    domain: str | None = None
    intent: str | None = None
    violations: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(self, llm: LLMProvider | None = None, knowledge: CompanyKnowledge | None = None):
        self.llm = llm or MockLLM()
        self.kb = knowledge or CompanyKnowledge()

    # ------------------------------------------------------------------ public
    def start(self, state: ConversationState, contact_type: str | None = None) -> TurnResult:
        if contact_type and contact_type in CONTACT_TYPE_ROLE and not state.role:
            state.role_hint = state.role = CONTACT_TYPE_ROLE[contact_type]
        company = self.kb.company_name
        intro = f"Hello, I'm an AI assistant{f' for {company}' if company else ''}."
        if state.role:
            agent = AGENTS[state.role]
            nxt = agent.next_question(state)
            state.stage = "collecting"
            draft = f"{intro} {agent.opener} {self._ask(state, *nxt)}"
        else:
            state.stage = "discovery"
            draft = f"{intro} I can help with commercial real estate enquiries. {self._ask(state, 'role', ROLE_QUESTION)}"
        return self._reply(state, draft, [], None, None)

    def handle(self, state: ConversationState, text: str) -> TurnResult:
        text = (text or "").strip()
        if not text:
            return self._reply(state, "Sorry, I didn't catch that. Could you say it again?", [], None, None)
        state.add("user", text)
        events: list[dict] = []
        intent = detect_intent(text)

        # 1. opt-out beats everything, even after the conversation ended
        if intent == Intent.OPT_OUT:
            if not state.flags.get("opt_out"):
                events.append({"type": "opt_out", "text": text})
            state.flags["opt_out"] = True
            state.stage = "ended"
            return self._reply(state, "Understood. I've noted your request and we won't contact you again. "
                                      "Sorry to have bothered you.", events, None, intent)
        if state.stage == "ended":
            return self._reply(state, ENDED_REPLY, events, None, intent)

        # 2. identity
        if intent == Intent.ASK_IDENTITY:
            company = self.kb.company_name
            draft = (f"I'm an AI assistant{f' for {company}' if company else ''}, not a person. "
                     "I can help with commercial real estate enquiries, or arrange for someone from our team to "
                     f"contact you. {self._reprompt(state)}")
            return self._reply(state, draft.strip(), events, None, intent)

        # 3. escalation and conversation control
        if intent == Intent.HUMAN_REQUEST:
            state.flags["human_requested"] = True
            events.append({"type": "human_handoff", "reason": "caller_request", "slots": dict(state.slots)})
            reply = HUMAN_REPLY + (" " + URGENT_NOTE if is_urgent(text) else "")
            return self._reply(state, reply, events, None, intent)
        if is_urgent(text):
            state.flags["urgent"] = True
            state.pending, state.last_question = "urgent_details", None
            events.append({"type": "urgent", "text": text})
            events.append({"type": "human_handoff", "reason": "urgent", "slots": dict(state.slots)})
            return self._reply(state, URGENT_NOTE + " If you can, tell me which property it is.", events, None, intent)
        if state.pending == "urgent_details":
            state.flags["urgent_details"] = text
            state.pending = None
            events.append({"type": "urgent_details", "text": text})
            return self._reply(state, "Thank you. I've passed that to our team.", events, None, intent)
        if intent == Intent.CALLBACK:
            return self._callback(state, text, events, intent)
        if intent == Intent.CONFUSED:
            return self._confused(state, events, intent)
        if intent == Intent.GOODBYE:
            return self._goodbye(state, events, intent)

        # 4. answer to the read-back
        if state.stage == "confirming" and intent in (Intent.AFFIRM, Intent.DENY):
            return self._confirmation_answer(state, text, intent, events)

        # 5. domain gate
        in_conv = state.role is not None or state.stage not in ("new", "discovery")
        domain, _ = classify_domain(text, in_conversation=in_conv)
        if domain == Domain.UNKNOWN and COMMISSION_RX.search(text):
            domain = Domain.CRE
        if domain == Domain.OFF_TOPIC:
            state.flags["off_topic_count"] = state.flags.get("off_topic_count", 0) + 1
            draft = f"{REDIRECT} {self._reprompt(state)}".strip()
            if state.flags["off_topic_count"] >= 3:
                draft = f"{draft} {HUMAN_OFFER}"
            return self._reply(state, draft, events, domain, intent)
        if domain == Domain.COMPANY:
            answer = self.kb.answer(text)
            if answer == UNKNOWN:
                events.append({"type": "knowledge_gap", "question": text})
            return self._reply(state, f"{answer} {self._reprompt(state)}".strip(), events, domain, intent)
        if domain == Domain.SMALL_TALK and not (intent == Intent.DENY and state.pending):
            greeting = "Hello! " if intent == Intent.GREETING else ""
            return self._reply(state, f"{greeting}{self._reprompt(state)}".strip() or ROLE_QUESTION,
                               events, domain, intent)
        if domain == Domain.UNKNOWN:
            return self._discovery(state, "I'm not sure I understood. ", events, domain, intent)

        # 6. business
        return self._business(state, text, intent, events, domain)

    # --------------------------------------------------------------- business
    def _business(self, state, text, intent, events, domain) -> TurnResult:
        ex0 = extract(text)
        role, strong = detect_role(text, ex0)
        if role and (state.role is None or (strong and role != state.role)):
            previous = state.role
            state.role = role
            state.stage = "collecting"
            state.pending = None
            events.append({"type": "role_selected", "role": role, "previous": previous})
        if state.role is None:
            return self._discovery(state, "Thanks. ", events, domain, intent)

        agent = AGENTS[state.role]
        s, pending = state.slots, state.pending
        category = ex0.property_category or s.get("property_category")
        ex = extract(
            text, timeline_pending=pending == "timeline",
            bare_currency=default_currency_for_city(s.get("city") or ex0.city) if pending == "budget" else None,
            bare_area_unit=(None if category == "commercial_land" else "sqft") if pending == "size" else None)

        changed = agent.absorb(state, ex)
        if state.role == "broker":
            if focus := detect_broker_focus(text):
                if s.get("broker_focus") != focus:
                    s["broker_focus"] = focus
                    changed.append("broker_focus")
        changed += self._absorb_pending(state, text, ex, intent)
        if state.pending in ("money_period", "money_basis"):
            changed += self._absorb_money_part(state, text)

        prefix = ""
        if COMMISSION_RX.search(text):
            prefix = COMMISSION_NOTE
            if ex.commission_pct is not None:
                prefix += f" I've noted your expectation of {ex.commission_pct:g}%."
            events.append({"type": "commission_mentioned", "pct": ex.commission_pct})

        # still waiting for the pending answer? decline/skip handling
        key = state.pending
        if key and key not in ("role", "correction") and not changed:
            asked_filled = agent.filled(state, key) or key in ("money_period", "money_basis") and not agent.money_gap(state)
            if not asked_filled and (SKIP_RX.search(text) or intent == Intent.DENY):
                state.skipped.append(key)
                prefix = (prefix + " Understood, I'll leave that open.").strip()

        if state.stage in ("confirming", "complete") and not changed and state.pending != "correction":
            if state.stage == "complete":
                return self._reply(state, "Is there anything else you would like me to note for our team?",
                                   events, domain, intent)
            return self._reply(state, f"Sorry, I didn't catch that. {agent.confirmation(state)}",
                               events, domain, intent)
        if state.pending == "correction" and not changed:
            state.ask_counts["correction"] = state.ask_counts.get("correction", 0) + 1
            if state.ask_counts["correction"] >= 3:
                return self._handoff(state, events, domain, intent, "I'm having trouble changing that.")
            return self._reply(state, "Sorry, which detail should I change? For example the location, size or budget.",
                               events, domain, intent)
        if changed and not prefix and state.stage == "collecting":
            prefix = "Got it."
        return self._next(state, agent, prefix, events, domain, intent)

    def _next(self, state, agent: BaseAgent, prefix, events, domain, intent) -> TurnResult:
        nxt = agent.next_question(state)
        if nxt:
            state.stage = "collecting"
            return self._reply(state, self._ask(state, nxt[0], nxt[1], prefix), events, domain, intent)
        state.stage, state.pending = "confirming", "confirm"
        state.last_question = agent.confirmation(state)
        return self._reply(state, f"{prefix} {state.last_question}".strip(), events, domain, intent)

    def _confirmation_answer(self, state, text, intent, events) -> TurnResult:
        agent = AGENTS[state.role]
        if intent == Intent.AFFIRM:
            agent.absorb(state, extract(text))  # "yes, my name is Ravi"
            result = agent.build_result(state)
            state.result, state.stage, state.pending, state.last_question = result, "complete", None, None
            events.append({"type": "enquiry_complete", "role": state.role, "result": result})
            return self._reply(state, agent.closing(state), events, None, Intent.AFFIRM, result=result)
        state.stage, state.pending = "collecting", "correction"
        state.last_question = "What would you like to change?"
        return self._reply(state, f"No problem. {state.last_question}", events, None, Intent.DENY)

    def _absorb_pending(self, state, text, ex: Extraction, intent) -> list[str]:
        """Accept short free-text answers to the question that is pending when the
        structured extractors found nothing."""
        key, s, changed = state.pending, state.slots, []
        plain = text.strip(" .!")
        words = plain.split()
        free = 0 < len(words) <= 6 and not any(c.isdigit() for c in plain) and "?" not in text
        if key == "name" and not ex.contact_name and free and not SKIP_RX.search(text) and intent != Intent.DENY:
            name = _LEAD_IN.sub("", plain).strip()
            parts = name.split()
            if (1 <= len(parts) <= 3 and all(p.replace("'", "").replace("-", "").isalpha() for p in parts)
                    and parts[0].lower() not in _WORD_NO_NAME):
                s["contact_name"] = name.title()
                changed.append("contact_name")
        elif key == "location" and not (ex.city or ex.locality) and free and not SKIP_RX.search(text) \
                and intent != Intent.DENY:
            s["location_text"] = plain
            changed.append("location_text")
        elif key == "timeline" and not ex.timeline and free and not SKIP_RX.search(text) and intent != Intent.DENY:
            s["timeline"] = {"kind": "free_text", "text": plain}
            changed.append("timeline")
        return changed

    @staticmethod
    def _absorb_money_part(state, text) -> list[str]:
        """Answer to 'per month or per year?' / 'total or per sq ft?' (only these parts change)."""
        from app.intelligence.entity_extractor import parse_period_basis
        money, key, low = state.slots.get("money"), state.pending, text.lower()
        if not money:
            return []
        period, basis, unit = parse_period_basis(text)
        if key == "money_period":
            period = period or ("month" if re.search(r"\bmonth", low) else "year" if re.search(r"\b(year|annum|annual)", low) else None)
            if period:
                money["period"] = period
                return ["money_period"]
        if key == "money_basis":
            if basis is None and re.search(r"\b(per|each)\b|\bsq", low):
                basis, unit = "per_area", (state.slots.get("area") or {}).get("unit") or "sqft"
            if basis:
                money["basis"] = basis
                if unit:
                    money["area_unit"] = unit
                return ["money_basis"]
        return []

    # ----------------------------------------------------------- side flows
    def _callback(self, state, text, events, intent) -> TurnResult:
        hint = time_hint(text)
        events.append({"type": "callback_requested", "when": hint, "text": text})
        state.flags["callback"] = hint or True
        if hint and hint not in ("right now", "now", "at the moment"):
            state.stage = "ended"
            return self._reply(state, f"No problem. I've noted a call back {hint}. Thank you for your time.",
                               events, None, intent)
        return self._reply(state, "No problem. When would be a good time for us to call you back?",
                           events, None, intent)

    def _confused(self, state, events, intent) -> TurnResult:
        state.confused_count += 1
        if state.confused_count >= 2:
            return self._handoff(state, events, None, intent, "I'm sorry for the confusion.")
        question = state.last_question or ROLE_QUESTION
        return self._reply(state, f"Sorry about that. Let me put it more simply. {question}", events, None, intent)

    def _handoff(self, state, events, domain, intent, lead) -> TurnResult:
        state.flags["human_requested"] = True
        events.append({"type": "human_handoff", "reason": "assistant_unable", "slots": dict(state.slots)})
        return self._reply(state, f"{lead} {HUMAN_REPLY}", events, domain, intent)

    def _goodbye(self, state, events, intent) -> TurnResult:
        if state.slots and state.stage in ("collecting", "confirming"):
            events.append({"type": "partial_capture", "role": state.role, "slots": dict(state.slots)})
            reply = "Thank you for your time. I've noted what you shared, and our team can follow up."
        else:
            reply = "Thank you for your time. Goodbye."
        state.stage = "ended"
        return self._reply(state, reply, events, None, intent)

    def _discovery(self, state, lead, events, domain, intent) -> TurnResult:
        state.discovery_asks += 1
        if state.discovery_asks >= 3:
            return self._handoff(state, events, domain, intent, "I'm having trouble understanding what you need.")
        state.stage = "discovery"
        return self._reply(state, self._ask(state, "role", ROLE_QUESTION, lead.strip()), events, domain, intent)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _ask(state, key, text, prefix="") -> str:
        state.pending, state.last_question = key, text
        state.ask_counts[key] = state.ask_counts.get(key, 0) + 1
        return f"{prefix} {text}".strip()

    @staticmethod
    def _reprompt(state) -> str:
        if state.stage == "confirming" and state.role:
            return AGENTS[state.role].confirmation(state)
        if state.last_question and state.pending:
            return state.last_question
        return ROLE_QUESTION if not state.role and state.stage != "complete" else ""

    def _reply(self, state, draft, events, domain, intent, result=None) -> TurnResult:
        domain_value = domain.value if isinstance(domain, Domain) else domain
        reply, violations = self._finalise(state, draft, domain_value)
        if violations:
            events.append({"type": "guardrail", "violations": violations})
        state.add("assistant", reply)
        return TurnResult(reply=reply, events=events, result=result, domain=domain_value,
                          intent=intent.value if isinstance(intent, Intent) else intent, violations=violations)

    def _finalise(self, state, draft, domain) -> tuple[str, list[str]]:
        agent = AGENTS.get(state.role) if state.role else None
        request = LLMRequest(system_prompt=build_system_prompt(self.kb.company_name, agent.label if agent else None),
                             history=state.history(), draft=draft, facts={"slots": dict(state.slots)})
        try:
            candidate = self.llm.generate(request)
        except Exception:  # noqa: BLE001  a provider failure must never break the conversation
            log.exception("LLM provider failed; using the rule-based draft")
            candidate = draft
        check = validate_response(candidate, domain=domain)
        if check.ok:
            return check.text, []
        violations = list(check.violations)
        fallback = validate_response(draft, domain=domain)
        if fallback.ok:
            return fallback.text, violations
        log.warning("draft failed guardrails (%s); using safe fallback", fallback.violations)
        return SAFE_FALLBACK, violations + [f"draft:{v}" for v in fallback.violations]
