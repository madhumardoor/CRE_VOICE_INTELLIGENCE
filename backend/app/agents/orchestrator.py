"""Central orchestrator (spec sections 5-6). It owns the order of every decision:
opt-out > human request > identity > callback > domain restriction > company
questions > the selected agent. The LLM provider can only rephrase an already
decided reply, and every reply is re-validated by the guardrails."""
import re
from dataclasses import dataclass, field

from app.agents.base import ADDENDUM, CLARIFY, BaseAgent
from app.agents.call_handling import (NUMBER_SOURCE_AGAIN, NUMBER_SOURCE_FIRST, CallLifecycleMixin,
                                      is_number_source_question, is_voicemail)
from app.agents.broker_agent import BrokerAgent
from app.agents.coworking_inventory_agent import CoworkingInventoryAgent
from app.agents.inventory_agent import InventoryAgent
from app.agents.management_agent import ManagementAgent
from app.agents.requirement_agent import RequirementAgent
from app.engines.llm import LLMProvider, get_llm_provider
from app.intelligence import formatting as F
from app.intelligence.company_knowledge import UNKNOWN as KB_UNKNOWN, CompanyKnowledge
from app.intelligence.conversation_memory import ConversationMemory
from app.intelligence.domain_classifier import Domain, classify_domain
from app.intelligence.entity_extractor import extract
from app.intelligence.human_escalation import HUMAN_REPLY
from app.intelligence.intent_detector import (Intent, detect_intent, has_time_hint, is_price_question, is_question,
                                             is_site_visit_request, _CONTACT_REQ as _CONTACT_REQ_RX)
from app.intelligence.response_guardrails import REDIRECT, validate_response
from app.intelligence.text_normalizer import normalize_chat

AGENTS: dict[str, BaseAgent] = {a.agent_type: a for a in
                                (RequirementAgent(), InventoryAgent(), CoworkingInventoryAgent(),
                                 BrokerAgent(), ManagementAgent())}
CONTACT_TYPE_AGENT = {
    "corporate_tenant": "requirement", "corporate_buyer": "requirement", "investor": "requirement",
    "property_owner": "inventory", "seller": "inventory", "developer": "inventory", "inventory_manager": "inventory",
    "broker": "broker", "property_operator": "management", "facility_manager": "management",
}
from app.intelligence.call_profiles import PROFILES, profile_for  # noqa: E402  (after CONTACT_TYPE_AGENT is defined above)

CONTACT_TYPE_AGENT.update({k: p.agent for k, p in PROFILES.items()})

# Contact types where the caller definitely HAS space — skip the role question entirely.
_SUPPLY_SIDE_TYPES: frozenset[str] = frozenset(
    k for k, p in PROFILES.items() if p.supply_side
) | {"property_owner", "seller", "developer", "inventory_manager", "property_operator"}


def _is_supply_side(contact_type: str | None) -> bool:
    return bool(contact_type and contact_type in _SUPPLY_SIDE_TYPES)


def _supply_side_opener(contact_type: str | None, profile) -> str:
    """Return the first real question for supply-side callers (no role check needed)."""
    if contact_type in ("coworking_operator", "managed_office_provider"):
        return "Great. Do you have any seats or space available right now that we could refer clients to?"
    if contact_type == "property_owner":
        return "What type of commercial property do you have — is it an office, warehouse, retail space or something else?"
    if contact_type == "developer":
        return "Could you tell me the project name and what type of space it is?"
    # Generic supply fallback
    return "What type of space do you have available, and in which city?"
ROLE_Q = "Is your business looking at expansion or new commercial space, or do you have space to offer?"
ROLE_YES = ("Happy to help. Which one fits you: are you looking for space, or do you have space to list?",
            "Sorry, I should be clearer. Do you need space for your business, or do you own space you'd like to rent out or sell?")
ENDED = "This conversation has ended."
UPSET_REPLY = ("I apologize for the inconvenience. Would you prefer that I call at another time, "
               "or have someone from our team contact you?")
UPSET_END = "I'm sorry for the trouble. I'll end the conversation here. Thank you for your time. Goodbye."
END_REPLY = ("Understood, I'll end the conversation here. If you'd prefer not to receive calls from us at all, "
             "just tell me and I'll record that. Thank you for your time. Goodbye.")
OPT_OUT_REPLY = ("Understood. I've noted your request and you will not be contacted again. "
                 "Thank you for your time. Goodbye.")

_BROKER = re.compile(r"\b(broker|brokerage|my clients?|mandates?|channel partner)\b", re.I)
_MANAGE = re.compile(r"\b(manage|managing|management|facility manager|maintenance|occupancy|vacant units?|"
                     r"tenant issues?|service agreements?|lease expir\w+)\b", re.I)
_SUPPLY = re.compile(r"\b(operators?|inventory|(i|we) (run|operate|manage) (a |an |our |my )?(co-?working|centres?|centers?|spaces?))\b|\b(i|we) (do |also |just |still )?(have|own)\b|\bavailable\b|\b(rent|lease) (it |them )?out\b|\bmy (property|properties|warehouse|"
                     r"office|shop|land|building|plot|hotel)\b|\bour (property|properties|warehouse|office|building|land|plot)\b|"
                     r"\b(offer|offering|landlord|owner)\b|\blist (my|our)\b|\b(hattira|hatra|hathira) ide\b|\bbhadege\b|\bkiraye (pe|par)\b|\bmere paas\b|\bi'?m the owner\b|\bwe are the owners?\b|\b(lend|lending|let out|letting out|"
                     r"give (it |them )?(on|for) rent|put (it |them )?(on|for) rent)\b", re.I)
_DEMAND = re.compile(r"\b(looking|looking for|need|needs|require|requirement|want|wants|searching|seeking|interested in|"
                     r"tenant|buyer|seeker|in need|expansion|expand|expanding|relocat\w+|"
                     r"beku|bekagide|bekitu|chahiye|chahie|zarurat|zaroorat|jarurat|"  # Kannada / Hindi: "want / need"
                     
                     r"new (office|space|premises|warehouse|shop)|"
                     r"looking to (buy|lease|rent))\b", re.I)


_PROCEED = re.compile(r"\b(now is fine|now'?s fine|go ahead|carry on|continue|i'?m free|free now|you can (ask|continue)|"
                      r"fine now|ok(ay)? now|it'?s fine|no problem)\b", re.I)
_HOW_ARE_YOU = re.compile(r"\bhegidhira\b|\bhegidira\b|\bhegiddira\b|\bkaise ho\b|\bkya haal\b|\bhow are you( doing)?\b|\bhow'?s it going\b|\bhow do you do\b|\bhow have you been\b", re.I)
_NOT_OWNER = re.compile(r"\b(i|we) (don'?t|do not) (have|own)\b|\bi'?m not (the )?(owner|an owner)\b|\bnot (the )?owner\b", re.I)


_KANNADA = re.compile(r"[\u0C80-\u0CFF]")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LANG_NOTICE = ("Thank you. I'm not able to continue in {lang} just yet. Could we please continue in English? "
               "You can also ask for someone from our team to contact you.")
EXPLAIN_REPLY = ("No worries, let me put it simply. We help companies find offices or warehouses when they grow or move, "
                 "and we help owners find tenants for empty space. Does anything like that sound familiar?")
_SAID_NO = re.compile(r"^(i said )?(no|nope|nah|none|not really)( thanks| thank you| sir| madam| sorry| not now| not at all)?$", re.I)
_UNSURE = re.compile(r"\b(no idea|i do ?n'?t know|not sure|what do you mean|don'?t understand|what is this|why should i)\b", re.I)
PRICE_NOTE = ("I can't confirm rents, prices or availability myself; our team will share verified details.")
SITE_VISIT_REPLY = ("Certainly. I'll note your interest in a site visit, and our team will arrange it once suitable "
                    "options are confirmed. I can't confirm a date or time myself.")

# WhatsApp / number handling
_WHATSAPP_RX = re.compile(r"\b(wh?a?ts?a+p+|wp|message|text|chat)\b", re.I)
_SAME_NUMBER_RX = re.compile(r"\b(same|this|current|yes|yep|yup|correct|right)\b", re.I)
_DIFF_NUMBER_RX = re.compile(r"\b(different|other|another|no|nope|change|not (the )?same)\b", re.I)
WHATSAPP_ASK = ("Is your WhatsApp number the same as the one you're calling from, "
                "or would you like to share a different number?")
WHATSAPP_SAME = "Perfect. I'll pass this number to our team and someone will WhatsApp you shortly with more details."
WHATSAPP_DIFF = ("Please share your WhatsApp number and our team will reach out to you there.")
CONTACT_NO_WHATSAPP = "I don't have a direct number to share right now, but I'll make sure our team contacts you."
CONTACT_CLOSER = "Is there anything else you'd like to add before I go?"


def _has_requirement_content(ex) -> bool:
    return bool(ex.property_category or ex.area or ex.money or ex.timeline)


@dataclass
class SessionState:
    memory: ConversationMemory = field(default_factory=ConversationMemory)
    agent_type: str | None = None
    contact_type: str | None = None
    status: str = "active"


@dataclass
class TurnResult:
    reply: str
    intent: str
    domain: str
    agent_type: str | None
    status: str
    ended: bool
    opt_out: bool = False
    escalation_requested: bool = False
    guardrail_violations: list[str] = field(default_factory=list)
    engine: str = "rules"
    latency_ms: int = 0  # how long this turn took to produce
    note: str = ""  # why: llm_error:..., hard_rule, rules_first, grounding_reverted

def select_agent(text: str, contact_type: str | None = None) -> str | None:
    if contact_type in CONTACT_TYPE_AGENT:
        return CONTACT_TYPE_AGENT[contact_type]
    if _BROKER.search(text):
        return "broker"
    if _MANAGE.search(text):
        return "management"
    if _SUPPLY.search(text):
        return "inventory"
    if _DEMAND.search(text):
        return "requirement"
    return None


class Orchestrator(CallLifecycleMixin):
    def __init__(self, kb: CompanyKnowledge | None = None, llm: LLMProvider | None = None):
        self.kb = kb or CompanyKnowledge()
        self.llm = llm or get_llm_provider("mock")

    @property
    def company(self) -> str:
        return self.kb.company_name or "our company"

    def opening_message(self, st: SessionState) -> str:
        st.memory.pending_slot = "convenient_time"
        profile = profile_for(st.contact_type)
        purpose = f" {profile.opener}" if profile else ""
        return (f"Hi, I'm an AI assistant calling from {self.company}.{purpose} "
                "Do you have a minute to speak?")

    # ---------- helpers ----------
    def _agent(self, st: SessionState) -> BaseAgent | None:
        return AGENTS.get(st.agent_type) if st.agent_type else None

    def _reask(self, st: SessionState) -> str:
        mem, agent = st.memory, self._agent(st)
        if mem.pending_slot == "role":
            return ROLE_Q
        if mem.pending_slot == "convenient_time":
            return "Is this a convenient time to speak?"
        if mem.pending_slot == ADDENDUM:
            return "Is there anything you'd like to add or correct?"
        if mem.pending_slot == CLARIFY and agent:
            key = mem.flags.get("clarify_key")
            need = agent._money_need(mem, key) if key else None
            return agent._clarify_question(mem, key, need) if need else ""
        s = agent.slot(mem.pending_slot) if agent else None
        return s.ask(mem) if s else ""

    def _seed_from_crm(self, st: SessionState) -> None:
        """Name and company that arrive with the call (CLI --name/--company, CRM list) are known: never re-ask them."""
        mem, agent = st.memory, self._agent(st)
        if not agent:
            return
        callee = str(mem.flags.get("callee_name") or "").strip()
        if callee and any(sl.name == "contact_name" for sl in agent.slots) and not mem.has("contact_name"):
            mem.set("contact_name", callee.split()[0], source="crm")
        company = str(mem.flags.get("callee_company") or "").strip()
        if company:
            for sl in agent.slots:
                if sl.name in ("brokerage_company", "organization") and not mem.has(sl.name):
                    mem.set(sl.name, company, source="crm")

    def _finish(self, st, status, reply, intent, domain, **kw) -> TurnResult:
        st.status = status
        st.memory.pending_slot = None
        return self._out(st, reply, intent, domain, ended=True, **kw)

    def _out(self, st, reply, intent, domain, ended=False, opt_out=False) -> TurnResult:
        draft = self.llm.rephrase(reply, language=st.memory.language, context={"agent": st.agent_type})
        g = validate_response(draft, domain=domain.value if isinstance(domain, Domain) else domain)
        return TurnResult(reply=g.text, intent=intent.value, domain=domain.value if isinstance(domain, Domain) else domain,
                          agent_type=st.agent_type, status=st.status, ended=ended or st.status != "active",
                          opt_out=opt_out, escalation_requested=bool(st.memory.flags.get("escalation_requested")),
                          guardrail_violations=g.violations)

    def _callback(self, st, text, intent, domain) -> TurnResult:
        mem = st.memory
        mem.flags["callback_requested"] = True
        if has_time_hint(text) and mem.pending_slot != "convenient_time":
            mem.set("callback_time", text.strip()[:120])
            return self._finish(st, "callback_scheduled",
                                "Of course. I've noted your preferred time and our team will call you then. Thank you. Goodbye.",
                                intent, domain)
        mem.pending_slot = "callback_time"
        return self._out(st, "Of course. When would be a convenient time for us to call you back? "
                                  "Or, if now is fine after all, just say so and we'll carry on.", intent, domain)

    # ---------- main entry ----------
    def handle(self, st: SessionState, text: str) -> TurnResult:
        mem = st.memory
        if st.status != "active":
            return self._out(st, ENDED, Intent.INFORMATION, "ended", ended=True)
        mem.turn += 1
        if is_number_source_question(normalize_chat(text)):  # never guess or invent where a number came from
            mem.flags["number_asked"] = mem.flags.get("number_asked", 0) + 1
            if mem.flags["number_asked"] >= 2:
                return self._finish(st, "closed_politely", NUMBER_SOURCE_AGAIN, Intent.INFORMATION, Domain.SMALL_TALK)
            return self._out(st, NUMBER_SOURCE_FIRST, Intent.INFORMATION, Domain.SMALL_TALK)
        if is_voicemail(text):  # a machine answered: leave a short message, never pitch
            return self.voicemail_reply(st)
        norm = normalize_chat(text)  # "u"->"you", "im"->"i'm"; the stored text stays as typed
        intent = detect_intent(norm)
        ex = extract(norm, timeline_pending=mem.pending_slot in ("timeline", "availability"))
        domain, _off = classify_domain(norm)
        if st.agent_type is None and st.contact_type in CONTACT_TYPE_AGENT:
            st.agent_type = CONTACT_TYPE_AGENT[st.contact_type]
        agent = self._agent(st)

        # Substantive content overrides weak conversational intents ("ok, I need an office").
        if intent in (Intent.GREETING, Intent.GOODBYE, Intent.AFFIRM, Intent.DENY, Intent.CONFUSED,
                      Intent.END_REQUEST, Intent.UPSET) and not ex.empty():
            intent = Intent.INFORMATION

        if intent == Intent.OPT_OUT:  # overrides every agent, score and sales objective
            mem.flags["opted_out"] = True
            return self._finish(st, "opted_out", OPT_OUT_REPLY, intent, domain, opt_out=True)
        if intent == Intent.HUMAN_REQUEST:
            mem.flags["escalation_requested"] = True
            return self._finish(st, "escalated", HUMAN_REPLY, intent, domain)
        if intent == Intent.CONTACT_REQUEST or mem.flags.get("_whatsapp_pending"):
            return self._handle_contact_request(st, text, intent, domain)
        if mem.flags.get("_collect_whatsapp"):
            # They're sending us their WhatsApp number — capture it, then continue
            mem.flags.pop("_collect_whatsapp", None)
            # Store any digit sequence that looks like a phone number
            phone_match = re.search(r"[\d\s\-+]{7,15}", text)
            if phone_match:
                mem.flags["whatsapp_number"] = re.sub(r"\s+", "", phone_match.group())
                tail = self._reask(st) or ""
                return self._out(st, f"Got it, I've noted your WhatsApp number. Our team will reach you there. {tail}".strip(),
                                 intent, domain)
            # Couldn't parse a number — just confirm and move on
            tail = self._reask(st) or ""
            return self._out(st, f"Noted. Our team will reach out to you. {tail}".strip(), intent, domain)
        script = "Kannada" if _KANNADA.search(text) else ("Hindi" if _DEVANAGARI.search(text) else None)
        if script and ex.empty():
            # Phase 3 adds real Kannada/Hindi. Until then be honest instead of guessing.
            mem.flags["detected_script"] = script.lower()
            tail = self._reask(st)
            return self._out(st, f"{LANG_NOTICE.format(lang=script)} {tail}".strip(), intent, domain)
        if mem.pending_slot == "callback_time":
            carries_on = (intent in (Intent.AFFIRM, Intent.GREETING) or _PROCEED.search(norm)
                          or (not has_time_hint(norm) and not ex.empty()))
            if not carries_on:
                mem.set("callback_time", text.strip()[:120])
                return self._finish(st, "callback_scheduled",
                                    "Thank you. I've noted that and our team will call you then. Goodbye.", intent, domain)
            mem.pending_slot = None  # the customer is free after all: carry on, no callback needed
            mem.flags["callback_requested"] = False
        if mem.pending_slot == "role" and _UNSURE.search(norm):
            return self._out(st, EXPLAIN_REPLY, intent, domain)  # explain, do not repeat the same question
        if intent == Intent.ASK_IDENTITY:
            tail = self._reask(st)
            return self._out(st, f"I'm an AI assistant, not a human, calling on behalf of {self.company}. "
                                 f"I help with commercial property enquiries such as leasing, buying and selling. {tail}".strip(),
                             intent, domain)
        # For supply-side contacts a bare "no" at the convenient_time stage is often
        # a clarification ("no, I'm a provider") not a callback request.  Only treat it
        # as callback when the _SUPPLY regex doesn't fire in the same utterance.
        _deny_to_callback = (
            intent == Intent.CALLBACK or
            (mem.pending_slot == "convenient_time" and intent == Intent.DENY
             and not (_is_supply_side(st.contact_type) or _SUPPLY.search(norm)))
        )
        if _deny_to_callback:
            return self._callback(st, text, intent, domain)

        if intent == Intent.END_REQUEST:  # customer wants to stop: end politely, offer a real opt-out
            return self._finish(st, "ended_by_customer", END_REPLY, intent, domain)
        if intent == Intent.UPSET:  # stay professional, never argue; end after a second occurrence
            mem.flags["upset_count"] = mem.flags.get("upset_count", 0) + 1
            if mem.flags["upset_count"] >= 2:
                return self._finish(st, "closed_politely", UPSET_END, intent, domain)
            return self._out(st, UPSET_REPLY, intent, domain)

        if mem.pending_slot == "convenient_time":
            mem.pending_slot = None
            if intent in (Intent.AFFIRM, Intent.GREETING):
                self._seed_from_crm(st)  # name / company from the call list are known: never ask for them
                q = (agent._next_prompt(mem) if agent else None)
                if q is None:
                    if _is_supply_side(st.contact_type):
                        # We know this caller has space: skip role and use a purpose-driven opener.
                        profile = profile_for(st.contact_type)
                        q = _supply_side_opener(st.contact_type, profile)
                        mem.pending_slot = agent.slots[0].name if agent else None
                    else:
                        mem.pending_slot = "role"
                        q = ROLE_Q
                return self._out(st, f"Thank you. {q}", intent, domain)
            # otherwise the customer answered directly: carry on below.

        if mem.pending_slot == "role" and agent is None and (intent == Intent.DENY or _SAID_NO.search(norm.strip(" .!,"))) and len(norm.split()) <= 4 and ex.empty():
            # "no" to "expansion, or space to offer?" means neither: never repeat the question; check once, then let go
            mem.flags["role_no_count"] = mem.flags.get("role_no_count", 0) + 1
            if mem.flags["role_no_count"] >= 2:
                return self._finish(st, "closed_politely",
                                    "No worries at all, thanks for your time. Have a good day. Goodbye.", intent, domain)
            return self._out(st, "No problem, thanks for telling me. Is there any commercial space you might need or have, "
                                 "now or later? If not, I'll let you get on with your day.", intent, domain)

        if domain == Domain.OFF_TOPIC:
            tail = self._reask(st)
            return self._out(st, f"{REDIRECT} {tail}".strip(), intent, domain)
        if domain == Domain.COMPANY:
            tail = self._reask(st)
            return self._out(st, f"{self.kb.answer(text)} {tail}".strip(), intent, domain)
        if intent == Intent.CONFUSED:
            msg = agent.repeat_simply(mem) if agent else (
                f"No problem. I'm an AI assistant helping with commercial property enquiries such as leasing, buying "
                f"and selling. {ROLE_Q}")
            return self._out(st, msg, intent, domain)
        if intent == Intent.GOODBYE and not (agent and mem.flags.get("summary_given")):
            if agent and mem.facts:
                note = f" {agent.closing_note}" if agent.closing_note else ""
                return self._finish(st, "completed", f"Thank you for your time. I've noted what you shared.{note} Goodbye.",
                                    intent, domain)
            return self._finish(st, "ended_early", "Thank you for your time. Goodbye.", intent, domain)
        if intent == Intent.GREETING and not agent:
            mem.pending_slot = "role"
            return self._out(st, f"Hello! {ROLE_Q}", intent, domain)
        if is_site_visit_request(norm):
            mem.set("site_visit_interest", True)
            if has_time_hint(norm):
                mem.set("site_visit_preference", text.strip()[:120])
            tail = self._reask(st) or ROLE_Q
            if not self._reask(st):
                mem.pending_slot = "role"
            return self._out(st, f"{SITE_VISIT_REPLY} {tail}", intent, domain)
        price_note = ""
        if is_question(norm) and not _has_requirement_content(ex) and not (agent and agent.owns_question(norm)):
            cre_signal = bool(ex.locality or ex.cities or ex.property_category or ex.transaction_type) and \
                domain != Domain.OFF_TOPIC
            tail = self._reask(st)
            if domain == Domain.CRE or cre_signal:
                if is_price_question(norm):
                    return self._out(st, f"{PRICE_NOTE} {tail}".strip(), intent, domain)
                return self._out(st, f"{KB_UNKNOWN} {tail}".strip(), intent, domain)  # never answer by guessing
            if agent is None:
                mem.pending_slot = "role"
            return self._out(st, f"{REDIRECT} {tail or ROLE_Q}".strip(), intent, domain)
        if is_price_question(norm):
            price_note = PRICE_NOTE + " "
        if _HOW_ARE_YOU.search(norm) and ex.empty():  # basic courtesies are allowed
            tail = self._reask(st)
            if not tail and agent is None:
                mem.pending_slot, tail = "role", ROLE_Q
            return self._out(st, f"I'm doing well, thank you for asking. {tail}".strip(), intent, domain)
        if domain == Domain.UNKNOWN and agent is None and ex.empty() and not (
                mem.pending_slot == "role" and select_agent(norm)):
            mem.pending_slot = "role"
            return self._out(st, f"I'm here to help with commercial real estate enquiries. {ROLE_Q}", intent, domain)

        # ----- substantive business message -----
        greet, note = "", ""
        if agent is None and ex.contact_name and not mem.has("contact_name"):
            mem.set("contact_name", ex.contact_name)
            greet = f"Nice to meet you, {ex.contact_name}. "
        if agent is None or mem.pending_slot == "role":
            chosen = select_agent(norm, st.contact_type) or (
                select_agent(mem.flags.get("held_text", "")) if mem.flags.get("held_text") else None)
            if chosen is None:
                if agent is None:
                    mem.flags["held_text"] = (mem.flags.get("held_text", "") + " " + text).strip()
                mem.pending_slot = "role"
                if intent == Intent.AFFIRM and ex.empty():  # "yes" to an either/or question: ask it differently
                    n = mem.flags["role_yes"] = mem.flags.get("role_yes", 0) + 1
                    return self._out(st, ROLE_YES[min(n, len(ROLE_YES)) - 1], intent, domain)
                if ex.property_category and not price_note:  # they named a property type but not which side they are on: say so, don't repeat
                    kind = F.describe("property_category", ex.property_category)
                    return self._out(st, f"Got it, {kind}. Are you looking for that kind of space, or do you have some to offer?",
                                     intent, domain)
                return self._out(st, f"{greet or 'Thanks. '}{price_note}{ROLE_Q}", intent, domain)
            if agent is None:
                st.agent_type, agent = chosen, AGENTS[chosen]
                if mem.flags.get("held_text"):
                    agent.absorb(mem, extract(mem.flags.pop("held_text")))
            elif chosen != st.agent_type:
                agent, note = self._switch(st, chosen), "Understood, I'll adjust for that. "
            if mem.pending_slot == "role":
                mem.pending_slot = None
        elif not st.contact_type and st.agent_type in ("requirement", "inventory"):
            other = select_agent(norm)
            if other in ("requirement", "inventory") and other != st.agent_type:
                if mem.flags.get("agent_switches", 0) >= 1:  # contradicting again: ask, do not ping-pong
                    mem.pending_slot = "role"
                    return self._out(st, f"Just to be sure, {ROLE_Q[0].lower() + ROLE_Q[1:]}", intent, domain)
                # "I have space" then "I'm looking for space": the customer changed role.
                agent, note = self._switch(st, other), "Understood, I'll adjust for that. "
            elif st.agent_type == "inventory" and _NOT_OWNER.search(norm) and ex.empty():
                mem.pending_slot = "role"
                return self._out(st, "Understood. Are you looking for commercial space, or are you a broker or "
                                     "property manager?", intent, domain)
        self._seed_from_crm(st)
        res = agent.step(mem, ex, text, intent)
        if res.end_status:
            return self._finish(st, res.end_status, res.text, intent, domain)
        return self._out(st, f"{greet}{note}{price_note}{res.text}", intent, domain)

    def _handle_contact_request(self, st: SessionState, text: str, intent, domain) -> TurnResult:
        """Caller asks for our number or wants to WhatsApp us. We don't share a number;
        instead we ask if we can reach them on WhatsApp and collect their number if different."""
        mem = st.memory
        is_whatsapp = _WHATSAPP_RX.search(text) or mem.flags.get("_whatsapp_pending")
        tail = self._reask(st) or ""

        # State machine: first time -> ask if same number; second time -> handle answer
        if not mem.flags.get("_whatsapp_pending"):
            if is_whatsapp:
                mem.flags["_whatsapp_pending"] = True  # only now is a yes/no answer to the "same number?" question due
                return self._out(st, WHATSAPP_ASK, intent, domain)  # one question at a time; the pending one is re-asked after
            # A plain request for our number: we never share one, and we asked nothing that needs an answer
            return self._out(st, f"{CONTACT_NO_WHATSAPP} {tail or CONTACT_CLOSER}".strip(), intent, domain)

        # Second turn: they answered the "same number?" question
        mem.flags.pop("_whatsapp_pending", None)
        if _SAME_NUMBER_RX.search(text) or intent == Intent.AFFIRM:
            mem.flags["whatsapp_same_number"] = True
            return self._out(st, f"{WHATSAPP_SAME} {tail or CONTACT_CLOSER}".strip(), intent, domain)
        if _DIFF_NUMBER_RX.search(text) or intent == Intent.DENY:
            mem.flags["whatsapp_different_number"] = True
            mem.flags["_collect_whatsapp"] = True
            return self._out(st, WHATSAPP_DIFF, intent, domain)
        # Unclear answer - treat as "same"
        mem.flags["whatsapp_same_number"] = True
        return self._out(st, f"{WHATSAPP_SAME} {tail or CONTACT_CLOSER}".strip(), intent, domain)

    def _switch(self, st: SessionState, new_type: str) -> BaseAgent:
        """Change agent mid-conversation, keeping every fact that still makes sense."""
        mem, agent = st.memory, AGENTS[new_type]
        st.agent_type = new_type
        if mem.has("transaction_type") and mem.get("transaction_type") not in agent.allowed_transactions:
            mem.facts.pop("transaction_type")
        mem.pending_slot, mem.asked = None, {}
        mem.flags.pop("noprog", None)
        mem.flags["agent_switches"] = mem.flags.get("agent_switches", 0) + 1
        return agent