"""Conversation engine where an LLM understands the caller and writes the reply, while code
keeps the state and enforces safety.

    caller text
      -> deterministic safety (opt-out, human request)      [never reaches the LLM]
      -> LLM: reply + role + language + extracted fields    [Claude]
      -> code: validate every field, merge into memory, switch agent, guardrail the reply
      -> TurnResult (same shape as the rules engine, so the API / DB / CLI are unchanged)

If the LLM is unavailable or returns something unusable, the existing rules engine answers
that turn instead, so a call never dies because of a network problem."""
import logging
import math
import time
import re
from typing import Any

from app.agents.base import ADDENDUM
from app.agents.call_handling import is_number_source_question, is_voicemail
from app.agents.orchestrator import (CONTACT_TYPE_AGENT, END_REPLY, OPT_OUT_REPLY, Orchestrator, SessionState,
                                     TurnResult)
from app.engines.llm.brain import ConversationBrain
from app.intelligence.call_profiles import profile_for
from app.intelligence.conversation_prompt import (ACTIONS, CATEGORIES, ROLES, TOPICS, build_system_prompt,
                                                  field_key)
from app.intelligence.domain_classifier import Domain
from app.intelligence.entity_extractor import CITIES, extract
from app.intelligence.human_escalation import HUMAN_REPLY, is_urgent
from app.intelligence.intent_detector import Intent, detect_intent, is_opt_out
from app.intelligence.response_guardrails import REDIRECT, validate_response
from app.intelligence.text_normalizer import normalize_chat

log = logging.getLogger(__name__)

REPEAT_ESCAPE = ("Sorry, I may not be explaining this well. Would you like someone from our team to call you "
                 "and explain properly, or shall I leave it for now?")
ROLE_AGENT = {"seeker": "requirement", "owner": "inventory", "broker": "broker", "manager": "management"}
TOPIC_DOMAIN = {"cre": Domain.CRE.value, "company": Domain.COMPANY.value, "small_talk": Domain.SMALL_TALK.value,
                "off_topic": Domain.OFF_TOPIC.value, "unclear": Domain.UNKNOWN.value}
OPENERS = {  # one natural sentence about why we are calling, per kind of contact
    "broker": "We're reaching out to people who work in commercial property.",
    "requirement": "We help businesses find commercial space.",
    "inventory": "We work with owners of commercial property.",
    "management": "We support people who manage commercial properties.",
}
_TITLES = {"mr", "mrs", "ms", "miss", "dr", "shri", "smt", "sri", "sir", "madam"}


def first_name(full: str | None) -> str | None:
    """'Mr. Rahul Shetty' -> 'Rahul'. We greet by first name only."""
    for tok in (full or "").replace(",", " ").split():
        if tok.strip(".").lower() not in _TITLES:
            return tok.strip(".")
    return None


def tighten_aside(reply: str) -> str:
    """For small talk and off-topic turns keep only the first sentence plus a closing question (no tangents)."""
    parts = re.split(r"(?<=[.!?\u0964])\s+", reply.strip())
    if len(parts) <= 1:
        return reply.strip()
    return parts[0] if "?" in parts[0] else " ".join([parts[0]] + ([parts[-1]] if "?" in parts[-1] else []))


MODEL_GIVE_UP = 2  # consecutive model failures before the rest of the call uses the instant rules engine
HISTORY_KEY, HISTORY_MAX = "_history", 16
MAX_SWITCHES = 3  # role flips allowed per call; beyond this the current role is kept
MAX_USER_CHARS = 1000
_UNITS = {"sqft": "sqft", "sq ft": "sqft", "sq.ft": "sqft", "sft": "sqft", "sqm": "sqm", "sq m": "sqm",
          "acre": "acre", "acres": "acre", "hectare": "hectare", "hectares": "hectare"}


# ---------------- value coercion: nothing from the model is trusted ----------------
def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        n = float(str(v).replace(",", "")) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) and n > 0 else None


def _text(v: Any, limit: int = 200) -> str | None:
    if not isinstance(v, str):
        return None
    t = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f]+", " ", v)).strip()
    return t[:limit] or None


def _area(v: Any) -> dict | None:
    if _num(v):
        return {"value": _num(v), "unit": "sqft"}
    if not isinstance(v, dict):
        return None
    unit = _UNITS.get(str(v.get("unit") or "sqft").lower().strip(), "sqft")
    if _num(v.get("value")):
        return {"value": _num(v["value"]), "unit": unit}
    lo, hi = _num(v.get("min")), _num(v.get("max"))
    return {"min": lo, "max": hi, "unit": unit} if lo and hi and lo <= hi else None


def _money(v: Any) -> dict | None:
    if not isinstance(v, dict) or not _num(v.get("value")):
        return None
    m: dict = {"value": _num(v["value"]), "currency": (_text(v.get("currency"), 3) or "INR").upper()}
    if _num(v.get("min")) and _num(v["min"]) < m["value"]:
        m["min"] = _num(v["min"])
    if v.get("period") in ("month", "year"):
        m["period"] = v["period"]
    if v.get("basis") in ("total", "per_area"):
        m["basis"] = v["basis"]
        if m["basis"] == "per_area":
            m["area_unit"] = "sqft"
    return m


def _timeline(v: Any, allow_text: bool = True):
    if isinstance(v, str):
        return _text(v, 80) if allow_text else None
    if not isinstance(v, dict):
        return None
    kind = v.get("kind")
    if kind in ("immediate", "next_month"):
        return {"value": 0 if kind == "immediate" else 1, "unit": "months", "kind": kind}
    n = _num(v.get("value"))
    unit = str(v.get("unit") or "").lower().rstrip("s") + "s"
    if kind in ("within", "in") and n and unit in ("days", "weeks", "months", "years"):
        return {"value": int(n), "unit": unit, "kind": kind}
    return _text(v.get("text"), 80) if allow_text else None


def _city(v: Any) -> str | None:
    t = _text(v, 60)
    return CITIES.get(t.lower(), t.title()) if t else None


_ROBOTIC_OPENER = re.compile(
    r"^\s*(certainly|absolutely|great question|i understand( that)?|"
    r"thank you for (sharing|letting me know|that|the information|the details)( that| this| the)?( information| details)?|"
    r"i'?d be happy to (help|assist)[^.!?]*)\s*[,.!:-]+\s*", re.I)


_LABEL = re.compile(r"\b(brokerage|brokers?)\b", re.I)
_LABEL_SWAP = {"brokerage": "company", "broker": "agent", "brokers": "agents"}


def scrub_labels(reply: str, caller_said: str) -> str:
    """Internal categories are notes, not words to say. If the caller never used the word, swap it for a plain one."""
    if _LABEL.search(caller_said or ""):
        return reply

    reply = re.sub(r"\b([Aa]) (?=broker\b)", lambda m: "An " if m.group(1) == "A" else "an ", reply)  # a broker -> an agent

    def swap(m: re.Match) -> str:
        new = _LABEL_SWAP[m.group(1).lower()]
        return new.capitalize() if m.group(1)[0].isupper() else new
    return _LABEL.sub(swap, reply)


_GENERIC_NAME = re.compile(r"(?:(?:a|an|the|my|our|managed|serviced|office|offices|space|spaces|warehouse|retail|shop|land|plot|"
                           r"commercial|property|building|coworking|co-working|shared|industrial|showroom)\s*)+", re.I)


def _join(reply: str, tail: str) -> str:
    """reply + follow-up question, with a full stop between them if the model left none."""
    reply = reply.strip()
    if reply and tail and reply[-1] not in ".!?\u0964":
        reply += "."
    return f"{reply} {tail}".strip()


def humanize(reply: str, max_words: int = 70) -> str:
    """Last line of defence for spoken style: drop chatbot-ish openers and trim rambling replies,
    keeping a closing question if there is one."""
    out = reply.strip()
    stripped = _ROBOTIC_OPENER.sub("", out, count=1)
    if stripped:
        out = stripped[:1].upper() + stripped[1:]
    if len(out.split()) > max_words:
        sentences = re.split(r"(?<=[.!?\u0964])\s+", out)
        if len(sentences) > 3:
            keep = sentences[:2] + ([sentences[-1]] if sentences[-1].rstrip().endswith("?") else sentences[2:3])
            out = " ".join(keep)
    return out


def _as_list(v: Any) -> list:
    return v if isinstance(v, list) else [v]


class LLMOrchestrator(Orchestrator):
    fast_path = False  # True (set by the factory for real calls): "yes"/"hello" answered instantly by rules
    def __init__(self, brain: ConversationBrain | None, kb=None, llm=None):
        super().__init__(kb=kb, llm=llm)
        self.brain = brain

    # ---------------- public API (same as Orchestrator) ----------------
    def opening_message(self, st: SessionState) -> str:
        msg = super().opening_message(st)
        role = st.agent_type or CONTACT_TYPE_AGENT.get(st.contact_type)
        name = first_name(st.memory.flags.get("callee_name"))
        org = _text(st.memory.flags.get("callee_company"), 80)
        hi = f"Hi {name}" if name else "Hi"
        if name and org:
            hi = f"Hi {name} from {org}"  # name and company come with the call: use them, never ask for them
        if st.agent_type and not st.contact_type:
            st.memory.flags["role_assumed"] = True  # a guess from our list, not something the caller told us
        prof = profile_for(st.contact_type)
        if prof:  # the kind of person is chosen by us: its own opener
            msg = f"{hi}, this is an AI assistant calling from {self.company}. {prof.opener} Do you have a minute?"
        elif role in OPENERS:  # we already know who we are calling (e.g. from the CRM)
            msg = f"{hi}, this is an AI assistant calling from {self.company}. {OPENERS[role]} Do you have a minute?"
        elif name:
            msg = (f"{hi}, this is an AI assistant calling from {self.company}. We help businesses and owners with "
                   "commercial property. Do you have a minute?")
        else:
            msg = (f"Hello, I'm an AI assistant calling on behalf of {self.company}. We help businesses and owners "
                   "with commercial property. Is this a convenient time to speak?")
        st.memory.flags[HISTORY_KEY] = [{"role": "assistant", "content": msg}]
        return msg

    def handle(self, st: SessionState, text: str) -> TurnResult:
        t0 = time.monotonic()
        if self.brain is None or st.status != "active":
            return self._timed(self._rules(st, text), t0)
        norm = normalize_chat(text)
        # Safety decisions stay deterministic: opt-out and human requests never wait on a model.
        if is_opt_out(norm) or is_voicemail(text) or is_number_source_question(norm) or detect_intent(norm) in (Intent.OPT_OUT, Intent.HUMAN_REQUEST):
            return self._timed(self._rules(st, text), t0, "hard_rule")
        if self.fast_path and st.memory.pending_slot == "convenient_time" and detect_intent(norm) in (Intent.AFFIRM, Intent.GREETING):
            return self._timed(self._rules(st, text), t0, "fast_path")  # "yes" / "hello": no need to wait for a model
        if st.memory.flags.get("llm_fail_streak", 0) >= MODEL_GIVE_UP:  # model too slow/unreachable: stop making callers wait
            return self._timed(self._rules(st, text), t0, "model_unavailable")
        try:
            data = self._ask_brain(st, text, norm)
            st.memory.flags["llm_fail_streak"] = 0
        except Exception as exc:  # network, auth, timeout, malformed output
            st.memory.flags["llm_errors"] = st.memory.flags.get("llm_errors", 0) + 1
            st.memory.flags["llm_fail_streak"] = st.memory.flags.get("llm_fail_streak", 0) + 1
            log.warning("LLM turn failed (%s: %s); using the rules engine for this turn", type(exc).__name__, exc)
            return self._timed(self._rules(st, text), t0, f"llm_error:{type(exc).__name__}: {str(exc)[:80]}")
        res = self._apply(st, text, norm, data)
        self._remember(st, text, res.reply)
        return self._timed(res, t0)

    def prime(self, st: SessionState) -> None:
        """Pre-read the long prompt once so the caller's first reply is not the slow one."""
        prime = getattr(self.brain, "prime", None)
        if prime:
            prime(build_system_prompt(self.kb, self._agent(st), st.memory), self._messages(st, "yes"))

    @staticmethod
    def _timed(res: TurnResult, t0: float, note: str = "") -> TurnResult:
        res.latency_ms = int((time.monotonic() - t0) * 1000)
        if note and not res.note:
            res.note = note
        return res

    # ---------------- rules fallback ----------------
    def _rules(self, st: SessionState, text: str) -> TurnResult:
        res = super().handle(st, text)
        res.engine = "rules"
        self._remember(st, text, res.reply)
        return res

    # ---------------- history ----------------
    def _remember(self, st: SessionState, user: str, reply: str) -> None:
        hist = st.memory.flags.setdefault(HISTORY_KEY, [])
        hist += [{"role": "user", "content": user[:MAX_USER_CHARS]}, {"role": "assistant", "content": reply}]
        if len(hist) > HISTORY_MAX:
            del hist[:len(hist) - HISTORY_MAX]

    def _messages(self, st: SessionState, text: str) -> list[dict]:
        hist = st.memory.flags.get(HISTORY_KEY, [])
        msgs = [{"role": h["role"], "content": h["content"]} for h in hist]
        if msgs and msgs[0]["role"] == "assistant":
            msgs.insert(0, {"role": "user", "content": "(phone call connected)"})
        return msgs + [{"role": "user", "content": text[:MAX_USER_CHARS]}]

    # ---------------- the LLM call ----------------
    def _ask_brain(self, st: SessionState, text: str, norm: str) -> dict:
        mem = st.memory
        if st.agent_type is None and st.contact_type in CONTACT_TYPE_AGENT:
            st.agent_type = CONTACT_TYPE_AGENT[st.contact_type]
        if is_urgent(norm):
            mem.flags["urgent"] = mem.flags["escalation_requested"] = True
        agent, callee = self._agent(st), mem.flags.get("callee_name")
        if agent and callee and any(sl.name == "contact_name" for sl in agent.slots) and not mem.has("contact_name"):
            mem.set("contact_name", first_name(callee) or callee, source="crm")  # known from the list: never re-ask
        company = _text(mem.flags.get("callee_company"), 80)
        if agent and company:
            for sl in agent.slots:
                if sl.name in ("brokerage_company", "organization") and not mem.has(sl.name):
                    mem.set(sl.name, company, source="crm")
        prof = profile_for(st.contact_type)
        system = build_system_prompt(self.kb, self._agent(st), mem, role_locked=st.contact_type in CONTACT_TYPE_AGENT,
                                     profile_block=prof.block if prof else "")
        data = self.brain.respond(system, self._messages(st, text))
        if not isinstance(data, dict) or not isinstance(data.get("reply"), str) or not data["reply"].strip():
            raise ValueError("brain returned no reply")
        squash = lambda t: re.sub(r"\W+", " ", t).strip().lower()
        if squash(data["reply"]) == squash(text):  # small models sometimes parrot the caller (e.g. unfamiliar scripts)
            raise ValueError("brain echoed the caller's message")
        return data

    # ---------------- apply the model's turn to the state ----------------
    def _apply(self, st: SessionState, text: str, norm: str, data: dict) -> TurnResult:
        mem = st.memory
        mem.turn += 1
        lang = _text(data.get("language"), 8)
        if lang and re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,4})?", lang):
            mem.language = lang.lower()
        topic = data.get("topic") if data.get("topic") in TOPICS else "unclear"
        domain = TOPIC_DOMAIN[topic]
        action = data.get("action") if data.get("action") in ACTIONS else "continue"
        try:
            intent = Intent(data.get("intent"))
        except ValueError:
            intent = Intent.INFORMATION

        self._set_role(st, data.get("role"), intent)
        fields = data.get("fields") if isinstance(data.get("fields"), dict) else {}
        agent = self._agent(st)
        if agent is None:  # role unknown: keep what was said until we know who is calling
            held = mem.flags.setdefault("held_fields", {})
            held.update({k: v for k, v in fields.items() if v not in (None, "", {}, [])})
        else:
            held = mem.flags.pop("held_fields", {})
            self._merge_fields(st, {**held, **fields})
            self._note_address(agent, mem, text)
        for n in (data.get("notes") if isinstance(data.get("notes"), list) else [])[:3]:
            note = _text(n, 160)
            if note and note not in mem.flags.setdefault("notes", []) and len(mem.flags["notes"]) < 20:
                mem.flags["notes"].append(note)
        self._sync_pending(st)

        reply = humanize(data["reply"])
        hist = mem.flags.get(HISTORY_KEY) or []
        reply = scrub_labels(reply, " ".join([text] + [h["content"] for h in hist if h["role"] == "user"]))
        last = next((h["content"] for h in reversed(hist) if h["role"] == "assistant"), "")
        if last and re.sub(r"\W+", " ", reply).lower() == re.sub(r"\W+", " ", last).lower():
            reply = REPEAT_ESCAPE  # the model said the same thing twice: change approach instead of looping
        if action == "opt_out":
            mem.flags["opted_out"] = True
            return self._emit(st, OPT_OUT_REPLY, Intent.OPT_OUT, domain, status="opted_out", opt_out=True)
        if action == "human":
            mem.flags["escalation_requested"] = True
            return self._emit(st, HUMAN_REPLY, Intent.HUMAN_REQUEST, domain, status="escalated")
        if action == "callback_scheduled":
            when = _text(fields.get("callback_time"), 120) or mem.get("callback_time")
            if when:
                mem.set("callback_time", when)
                mem.flags["callback_requested"] = True
                return self._emit(st, reply, Intent.CALLBACK, domain, status="callback_scheduled")
            action = "continue"  # no time given yet: keep the call open and let the reply ask for it
        if intent == Intent.CALLBACK:
            mem.flags["callback_requested"] = True
        if action == "end_conversation":
            if intent == Intent.END_REQUEST or not self._agent(st) or not mem.facts:
                status = "ended_by_customer" if intent == Intent.END_REQUEST else "ended_early"
            else:
                status = "completed"
            return self._emit(st, reply, intent, domain, status=status)
        return self._emit(st, reply, intent, domain)

    def _set_role(self, st: SessionState, role: Any, intent: Intent | None = None) -> None:
        mem = st.memory
        if (role == "unknown" and intent == Intent.DENY and mem.flags.get("role_assumed")
                and st.contact_type not in CONTACT_TYPE_AGENT and st.agent_type):
            held = mem.flags.setdefault("held_fields", {})  # keep what we learned, drop the guessed role
            held.update({k: f.value for k, f in mem.facts.items() if k in ("contact_name", "organization")})
            st.agent_type, mem.pending_slot = None, "role"
            mem.flags.pop("role_assumed", None)
            return
        wanted = ROLE_AGENT.get(role) if role in ROLES else None
        if not wanted or wanted == st.agent_type or st.contact_type in CONTACT_TYPE_AGENT:
            return
        mem.flags.pop("role_assumed", None)  # the caller has now told us who they are
        if st.agent_type is None:
            st.agent_type = wanted
        elif st.memory.flags.get("agent_switches", 0) < MAX_SWITCHES:
            self._switch(st, wanted)

    def _merge_fields(self, st: SessionState, fields: dict) -> None:
        mem, agent = st.memory, self._agent(st)
        for s in agent.slots:
            raw = fields.get(field_key(s))
            if raw in (None, "", {}, []):
                continue
            try:
                self._store(agent, mem, s, raw)
            except Exception as exc:  # a bad field must never break the call
                log.warning("ignored field %s: %s", s.name, exc)
        when = _text(fields.get("callback_time"), 120)
        if when:
            mem.set("callback_time", when)

    @staticmethod
    def _note_address(agent, mem, text: str) -> None:
        """The model often keeps only one place word of "adugodi koramangala bangalore"; keep the whole address from what the caller said."""
        if not any(s.kind in ("city", "locality") for s in agent.slots):
            return
        try:
            ex = extract(text)
        except Exception:  # noqa: BLE001  (never let this break a call)
            return
        if not ex.address:
            return
        old = mem.get("address")
        if not old or len(ex.address) >= len(old):
            mem.set("address", ex.address)
        loc = mem.get("locality")
        if ex.locality and loc != ex.locality and (not loc or str(loc).lower() in ex.locality.lower()):
            mem.set("locality", ex.locality)

    @staticmethod
    def _store(agent, mem, s, raw) -> None:
        k = s.kind
        if k == "category":
            vals = [v for v in _as_list(raw) if v in CATEGORIES]
            if vals:
                mem.add_to_list(s.name, vals) if s.multi else mem.set(s.name, vals[0])
        elif k == "transaction":
            if raw in agent.allowed_transactions:
                mem.set(s.name, raw)
        elif k == "city":
            cities = [c for c in (_city(v) for v in _as_list(raw)) if c]
            if cities:
                mem.add_to_list(s.name, cities) if s.multi else mem.set(s.name, cities[0])
        elif k == "locality":
            if (t := _text(raw, 60)):
                mem.set(s.name, t)
        elif k == "area":
            if (a := _area(raw)):
                mem.set(s.name, a)
        elif k == "money":
            if (m := _money(raw)):
                mem.set(s.name, m)
        elif k in ("timeline", "timing"):
            if (t := _timeline(raw)) is not None:
                mem.set(s.name, t)
        elif k == "grade":
            g = str(raw).strip().upper()[:1]
            if g in ("A", "B", "C"):
                mem.set(s.name, g)
        elif k == "bool":
            if isinstance(raw, bool):
                mem.set(s.name, raw)
        elif k == "name":
            if (t := _text(raw, 60)):
                mem.set(s.name, t)
        elif (t := _text(raw)):  # text
            if s.name == "property_name" and _GENERIC_NAME.fullmatch(t.strip()):
                return  # "managed office space" describes the property; it is not its name
            mem.set(s.name, t)

    def _sync_pending(self, st: SessionState) -> None:
        """Keep the rules-engine bookkeeping truthful so a fallback turn continues from the right place."""
        mem, agent = st.memory, self._agent(st)
        if agent is None:
            mem.pending_slot = "role"
            return
        missing = agent.missing(mem)
        if missing:
            mem.pending_slot = missing[0]
            mem.flags.pop("summary_given", None)
        else:
            mem.pending_slot = ADDENDUM
            mem.flags["summary_given"] = True

    # ---------------- output ----------------
    def _emit(self, st, reply, intent, domain, status=None, opt_out=False) -> TurnResult:
        if status:
            st.status = status
            st.memory.pending_slot = None
        if domain in (Domain.OFF_TOPIC.value, Domain.SMALL_TALK.value) and st.status == "active":
            reply = tighten_aside(reply)  # no tangents: one short line, then back to business
            if domain == Domain.OFF_TOPIC.value and len(reply.split()) <= 2 and "?" not in reply:
                reply = "Sorry, I can only help with commercial property."  # a bare "Sure!" would sound like agreeing
        if domain in (Domain.OFF_TOPIC.value, Domain.SMALL_TALK.value) and st.status == "active" and "?" not in reply:
            reply = _join(reply, self._reask(st))  # a refusal or aside alone leaves the call going nowhere
        if st.status == "active" and "?" not in reply and intent not in (Intent.GOODBYE, Intent.END_REQUEST):
            reply = _join(reply, self._reask(st) or ('Does any of that sound like something you deal with?' if not st.agent_type else ''))
        g = validate_response(reply, domain=None)
        text = g.text
        if g.violations:
            log.warning("guardrail blocked LLM reply: %s", g.violations)
            if domain == Domain.OFF_TOPIC.value and st.status == "active":
                text = f"{REDIRECT} {self._reask(st)}".strip()
            elif st.status != "active":
                text = {"opted_out": OPT_OUT_REPLY, "escalated": HUMAN_REPLY,
                        "ended_by_customer": END_REPLY}.get(st.status, "Thank you for your time. Goodbye.")
        return TurnResult(reply=text, intent=intent.value, domain=domain, agent_type=st.agent_type, status=st.status,
                          ended=st.status != "active", opt_out=opt_out,
                          escalation_requested=bool(st.memory.flags.get("escalation_requested")),
                          guardrail_violations=g.violations, engine="llm")
