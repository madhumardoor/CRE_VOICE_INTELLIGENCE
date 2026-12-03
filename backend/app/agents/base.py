"""Slot-filling engine shared by the four agents. An agent only decides which
facts it still needs and how to ask for them; it never invents facts, never asks
for something already known, and never writes to the property tables (inventory
changes need human confirmation and arrive in a later phase)."""
import re
from dataclasses import dataclass, field
from typing import Callable

from app.intelligence import formatting as F
from app.intelligence.conversation_memory import ConversationMemory
from app.intelligence.entity_extractor import CITIES, Extraction
from app.intelligence.intent_detector import Intent

CLARIFY = "__clarify_money"
ADDENDUM = "__addendum"
_SKIP = re.compile(r"\b(estimate|you decide|don'?t know|do not know|not sure|no idea|skip|prefer not|rather not|can'?t say|later)\b", re.I)
_LEAD = re.compile(r"^\s*(it'?s|it is|that'?s|we are|i am|i'm|this is|my name is|name is|the name is|"
                   r"we'?re|its|call me)\s+", re.I)


_NOT_A_NAME = re.compile(r"\b(manage|managing|have|need|want|looking|own|owner|broker|lease|rent|buy|sell|office|"
                         r"warehouse|property|building|company|available|we|our|my|is|are|was|the|a|an)\b", re.I)


def looks_like_name(val: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z.' -]{0,40}", val)) and len(val.split()) <= 4 and not _NOT_A_NAME.search(val)


_STOP = {"where", "when", "which", "whose", "whom", "i", "im", "i'm", "me", "my", "you", "your", "u", "we", "our", "what", "why", "how", "who", "not", "no", "yes",
         "is", "are", "was", "am", "do", "does", "did", "can", "will", "would", "stop", "this", "that", "it", "just",
         "had", "have", "has", "going", "go", "walk", "available", "now", "later", "call", "mean", "means"}
_META = re.compile(r"\b(what|why|how|who|whom|where|when|which|stupid|idiot|useless|nonsense|rubbish|annoying|irritating|you|your|u|"
                   r"mean|accurate|wrong|shut up)\b", re.I)


def looks_like_entity(val: str) -> bool:
    """An organisation / property name: short, no pronouns or verbs of ordinary chat."""
    words = val.split()
    return (0 < len(words) <= 6 and bool(re.fullmatch(r"[\w&.,'()/ -]+", val))
            and not any(w.lower().strip(".,'") in _STOP for w in words))


@dataclass
class Slot:
    name: str
    kind: str  # category transaction city locality area money timeline timing grade name text bool
    question: "str | Callable[[ConversationMemory], str]"
    hint: str = ""
    label: str = ""
    required: bool = True
    multi: bool = False
    when: Callable[[ConversationMemory], bool] | None = None
    sentence: bool = False  # free-form answer (a sentence is fine), e.g. "85% occupied"

    def ask(self, mem: ConversationMemory) -> str:
        return self.question(mem) if callable(self.question) else self.question


@dataclass
class AgentReply:
    text: str
    end_status: str | None = None
    escalate: bool = False
    changed: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    return _LEAD.sub("", text.strip()).strip(" .,!?\"'")


class BaseAgent:
    agent_type = ""
    slots: list[Slot] = []
    allowed_transactions: set[str] = set()
    closing_note = ""

    # ---------- helpers ----------
    def slot(self, name: str | None) -> Slot | None:
        return next((s for s in self.slots if s.name == name), None)

    def missing(self, mem: ConversationMemory) -> list[str]:
        return [s.name for s in self.slots if s.required and not mem.has(s.name)
                and (not s.when or s.when(mem))]

    def _money_keys(self) -> list[str]:
        return [s.name for s in self.slots if s.kind == "money"]

    _CORRECTION_CUE = re.compile(r"\b(actually|sorry|not|no|instead|rather|change[sd]?|changing|switch\w*|meant|mean|mistake|wrong|"
                                 r"correction|make it|should be|second thought)\b", re.I)

    def _may_replace(self, mem: ConversationMemory, slot: str) -> bool:
        """An existing answer is replaced when we just asked for it, the message is short (an answer), or it sounds like a correction."""
        text = mem.flags.get("_turn_text", "")
        return mem.pending_slot == slot or len(text.split()) <= 4 or bool(self._CORRECTION_CUE.search(text))

    # ---------- extraction -> memory ----------
    def _map(self, mem: ConversationMemory, ex: Extraction) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []

        def put(key, status):
            if status in ("new", "changed"):
                out.append((key, status))

        for s in self.slots:
            k = s.kind
            if k == "category":
                vals = ex.property_categories if s.multi else ([ex.property_category] if ex.property_category else [])
                if vals and not s.multi and mem.has(s.name) and vals[0] != mem.get(s.name) and not self._may_replace(mem, s.name):
                    vals = []  # "...share the details in office": a passing mention is not a correction
                if vals:
                    put(s.name, mem.add_to_list(s.name, vals) if s.multi else mem.set(s.name, vals[0]))
            elif k == "transaction" and ex.transaction_type in self.allowed_transactions:
                put(s.name, mem.set(s.name, ex.transaction_type))
            elif k == "city":
                if not s.multi and len(ex.cities) > 1 and not mem.has(s.name):
                    mem.flags["city_options"] = list(ex.cities)  # ambiguous: ask, do not guess
                elif not s.multi and len(ex.cities) > 1:
                    pass  # already known; several places mentioned in passing
                elif s.multi and ex.cities:
                    put(s.name, mem.add_to_list(s.name, ex.cities))
                elif ex.city:
                    put(s.name, mem.set(s.name, ex.city, "inferred" if ex.city_inferred else "stated"))
            elif k == "locality" and ex.locality:
                cur = mem.get(s.name)
                if (cur and ex.locality != cur and ex.locality.lower() in str(cur).lower()
                        and not self._CORRECTION_CUE.search(mem.flags.get("_turn_text", ""))):
                    continue  # "koramangala" repeated after "Adugodi Koramangala": keep the fuller area
                put(s.name, mem.set(s.name, ex.locality))
            elif k == "area" and ex.area:
                put(s.name, mem.set(s.name, ex.area))
            elif k == "money" and ex.money:
                put(s.name, mem.set(s.name, ex.money))
            elif k in ("timeline", "timing") and ex.timeline:
                put(s.name, mem.set(s.name, ex.timeline))
            elif k == "grade" and ex.building_grade:
                put(s.name, mem.set(s.name, ex.building_grade))
            elif k == "headcount" and ex.headcount:
                put(s.name, mem.set(s.name, ex.headcount))
            elif k == "name" and ex.contact_name:
                put(s.name, mem.set(s.name, ex.contact_name))
        self._note_address(mem, ex)
        return out

    def _note_address(self, mem: ConversationMemory, ex: Extraction) -> None:
        """Keep everything the caller said about where it is ("Adugodi Koramangala Bangalore"), not just the parts we know."""
        if ex.address and any(s.kind in ("city", "locality") for s in self.slots):
            old = mem.get("address")
            if not old or len(ex.address) >= len(old):  # a fuller address replaces; a shorter repeat never shrinks it
                mem.set("address", ex.address)

    def _capture_pending(self, mem, ex, text, intent, changed) -> bool:
        s = self.slot(mem.pending_slot)
        if not s or mem.has(s.name):
            return False
        # "no idea" / "i don't know" / "not sure" on ANY slot → skip it and move on
        if _SKIP.search(text) and not ex.money and s.kind not in ("bool",):
            mem.flags.setdefault("skipped", []).append(s.name)
            return True
        if s.kind == "area" and (m := re.fullmatch(r"\s*(\d[\d,]*(?:\.\d+)?)\s*", text)):
            n = float(m.group(1).replace(",", ""))  # a bare number answering "how much area" means square feet
            if n > 0:
                mem.set(s.name, {"value": int(n) if n.is_integer() else n, "unit": "sqft"})
                changed.append((s.name, "new"))
                return True
        if s.kind == "money" and not ex.money and (m := re.fullmatch(r"\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|thousand)?\s*", text, re.I)):
            n = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)  # a bare number answering "what rent/price"
            if n > 0:
                mem.set(s.name, {"value": int(n) if n.is_integer() else n, "currency": "INR", "min": None,
                                 "original_text": text.strip(), "period": None, "basis": None, "area_unit": None})
                changed.append((s.name, "new"))
                return True
        if s.kind == "locality" and ex.cities and not changed and not text.rstrip().endswith("?"):
            rest = text
            for c in list(ex.cities) + [k for k, v in CITIES.items() if v in ex.cities]:
                rest = re.sub(rf"\b{re.escape(c)}\b", " ", rest, flags=re.I)  # "Adugodi Bangalore" -> "Adugodi"
            rest = _clean(rest)
            if rest and len(rest.split()) <= 3 and re.fullmatch(r"[A-Za-z.' -]+", rest) and not _META.search(rest):
                mem.set(s.name, rest.title())
                changed.append((s.name, "new"))
                return True
        if s.kind == "bool":
            _BOOL_YES = re.compile(
                r"\b(yes|yeah|yep|yup|sure|correct|right|absolutely|definitely|of course|ok|okay|fine|alright"
                r"|i am|i'm|we are|we're|owner|i own|we own|authoris|authorized|allowed|i have authority"
                r"|authorised|mandate|yes i am|i'm the owner|we are the owners?)\b", re.I)
            _BOOL_NO = re.compile(
                r"\b(no|nope|nah|not really|don't|do not|i'm not|i am not|we are not|not the owner"
                r"|not authoris|not authorized|no authority)\b", re.I)
            if intent == Intent.AFFIRM or _BOOL_YES.search(text):
                mem.set(s.name, True)
            elif intent == Intent.DENY or _BOOL_NO.search(text):
                mem.set(s.name, False)
            else:
                return False
            changed.append((s.name, "new"))
            return True
        if (s.kind in ("text", "city", "locality", "name", "timing") and not changed and ex.empty()
                and not text.rstrip().endswith("?")):
            if _SKIP.search(text):
                mem.flags.setdefault("skipped", []).append(s.name)
                return True
            val = _clean(text)
            if not val or len(text) > 160 or _META.search(text):
                return False  # a question, complaint or aside is not an answer
            if s.kind == "name":
                ok = looks_like_name(val)
            elif s.kind in ("city", "locality"):
                words = val.split()
                simple = 1 <= len(words) <= 2 and all(re.fullmatch(r"[A-Za-z.'-]+", w) for w in words) \
                    and not any(w.lower() in _STOP for w in words)
                typed_as_name = all(w[:1].isupper() for w in words)
                second_try = mem.flags.get("noprog", {}).get(s.name, 0) >= 1
                ok = simple and (typed_as_name or second_try or (s.kind == "locality" and len(words) == 1 and len(val) >= 4))
            elif s.sentence or s.kind == "timing":
                ok = True
            else:
                ok = looks_like_entity(val)
            if not ok:
                return False
            if s.kind == "city":
                val = CITIES.get(val.lower(), val.title())
            elif s.kind in ("locality", "name"):
                val = val.title()
            mem.set(s.name, val)
            changed.append((s.name, "new"))
            return True
        if _SKIP.search(text):
            mem.flags.setdefault("skipped", []).append(s.name)
        return False

    # ---------- money clarification ----------
    def _money_need(self, mem: ConversationMemory, key: str) -> str | None:
        m = mem.get(key)
        if not m or mem.get("transaction_type") != "lease":
            return None
        if m.get("basis") is None and m.get("period") and m["value"] >= 5000:
            m["basis"], m["basis_inferred"] = "total", True  # e.g. "25 lakhs per month"
        need_p, need_b = not m.get("period"), m.get("basis") is None
        return "both" if need_p and need_b else "period" if need_p else "basis" if need_b else None

    def _apply_clarification(self, mem: ConversationMemory, text: str) -> None:
        key = mem.flags.get("clarify_key")
        m = mem.get(key) if key else None
        if not m:
            return
        low = text.lower()
        if re.search(r"\b(month|monthly)\b", low):
            m["period"] = "month"
        elif re.search(r"\b(year|yearly|annual|annually|annum)\b", low):
            m["period"] = "year"
        if re.search(r"\b(sq|square|psf|per area|per foot|per sft)\b", low):
            m["basis"] = "per_area"
            m["area_unit"] = "sqm" if re.search(r"\b(sqm|square met|sq m\b)", low) else (m.get("area_unit") or "sqft")
        elif re.search(r"\b(total|overall|whole|entire|lump)\b", low):
            m["basis"] = "total"

    def _clarify_question(self, mem, key, need) -> str:
        m = mem.get(key)
        amt = F.fmt_amount(m["value"], m.get("currency") or "INR")
        if need == "period":
            return f"Just to confirm, is {amt} per month or per year?"
        if need == "basis":
            return f"Is {amt} per square foot, or the total amount?"
        return f"Just to confirm, is {amt} per month or per year, and is it per square foot or the total amount?"

    # ---------- next prompt ----------
    def _next_prompt(self, mem: ConversationMemory, simple: bool = False) -> str | None:
        for key in self._money_keys():
            need = self._money_need(mem, key)
            ck = f"{CLARIFY}:{key}"
            if need and mem.asked.get(ck, 0) < 2:
                mem.asked[ck] = mem.asked.get(ck, 0) + 1
                mem.pending_slot, mem.flags["clarify_key"] = CLARIFY, key
                return self._clarify_question(mem, key, need)
        skipped = mem.flags.get("skipped", [])
        for s in self.slots:
            if mem.has(s.name) or s.name in skipped or (s.when and not s.when(mem)):
                continue
            if mem.asked.get(s.name, 0) >= (2 if s.required else 1):
                continue
            mem.asked[s.name] = mem.asked.get(s.name, 0) + 1
            mem.pending_slot = s.name
            return s.ask(mem)
        return None

    def repeat_simply(self, mem: ConversationMemory) -> str:
        s = self.slot(mem.pending_slot)
        if s:
            return f"No problem. Let me put that more simply. {s.hint or s.ask(mem)}"
        return "No problem. In short, I'm collecting a few details so our team can help you."

    # ---------- summary / closing ----------
    def summary(self, mem: ConversationMemory) -> str:
        parts = []
        for s in self.slots:
            if mem.has(s.name) and s.name not in ("contact_name",):
                v = F.describe(s.name, mem.get(s.name))
                parts.append(f"{s.label or s.name}: {v}")
        if not parts:
            return "I haven't captured any details yet."
        # Split into two chunks so the spoken summary stays short and listenable
        mid = (len(parts) + 1) // 2
        line1 = "; ".join(parts[:mid])
        line2 = "; ".join(parts[mid:])
        dot = lambda t: t if t.endswith(".") else t + "."  # "sq. ft." already ends with a full stop
        if line2:
            return f"Here's what I have — {dot(line1)} Also: {dot(line2)}"
        return f"Here's what I have: {dot(line1)}"

    def extra(self, mem, ex, text, notes) -> None:  # agent-specific hook
        pass

    def owns_question(self, text: str) -> bool:
        """True when this agent has a specific, safe way to answer a question (e.g. commission terms)."""
        return False

    def skip_capture(self, text: str) -> bool:
        """True when the message must not be stored as the answer to the pending question."""
        return False

    def absorb(self, mem: ConversationMemory, ex: Extraction) -> None:
        """Store facts from an earlier message made before the agent was known."""
        self._map(mem, ex)

    # ---------- main step ----------
    def step(self, mem: ConversationMemory, ex: Extraction, text: str, intent: Intent) -> AgentReply:
        mem.flags["_turn_text"] = text
        if mem.pending_slot == CLARIFY:
            self._apply_clarification(mem, text)
            mem.pending_slot = None
        prev_pending = mem.pending_slot
        retract_note = ""
        if ex.negated_transaction and mem.get("transaction_type") == ex.negated_transaction:
            # "I'm not leasing now": the earlier answer no longer holds. Keep it in the audit trail and re-ask.
            mem.flags.setdefault("retracted", []).append(
                {"field": "transaction_type", "value": mem.facts["transaction_type"].value, "turn": mem.turn})
            mem.facts.pop("transaction_type")
            mem.asked["transaction_type"] = 0
            retract_note = "Understood, I've removed that. "
        changed = self._map(mem, ex)
        captured = False
        if not self.skip_capture(text):
            captured = self._capture_pending(mem, ex, text, intent, changed)
        notes: list[str] = []
        self.extra(mem, ex, text, notes)

        options = mem.flags.pop("city_options", None)
        if options:
            names = " and ".join([", ".join(options[:-1]), options[-1]] if len(options) > 2 else options)
            mem.pending_slot = next((s.name for s in self.slots if s.kind == "city"), mem.pending_slot)
            return AgentReply(f"I noticed more than one city: {names}. Which one is the property in?")
        if retract_note:
            q = self._next_prompt(mem)
            return AgentReply(f"{retract_note}{q}".strip())

        # Honest feedback when the message did not answer the pending question.
        pend = self.slot(prev_pending)
        lead = ""
        progressed = changed or captured or notes or any(f.turn == mem.turn for f in mem.facts.values())
        if pend and not mem.flags.get("summary_given") and not progressed:
            counts = mem.flags.setdefault("noprog", {})
            counts[pend.name] = counts.get(pend.name, 0) + 1
            if counts[pend.name] == 1:
                return AgentReply(f"Sorry, I didn't quite catch that. {pend.hint or pend.ask(mem)}")
            mem.flags.setdefault("skipped", []).append(pend.name)  # second miss: move on, keep it as missing
            lead = "No problem, we can come back to that. "
        elif pend and progressed:
            mem.flags.get("noprog", {}).pop(pend.name, None)

        new_phrases, corrections, bool_noted = [], [], False
        for key, status in changed:
            s = self.slot(key)
            if key == "contact_name":
                continue
            if status == "changed":
                old = mem.facts[key].history[-1]["value"]
                corrections.append(f"Updated {s.label or key} to {F.describe(key, mem.get(key), plain=True)} "
                                   f"(earlier you said {F.describe(key, old, plain=True)}).")
            elif s.kind == "bool":
                bool_noted = True
            else:
                new_phrases.append(F.describe(key, mem.get(key)))
        ack = ""
        if corrections:
            ack = " ".join(corrections)
        if new_phrases:
            ack = (ack + " " if ack else "") + "Thanks, I've noted " + ", ".join(new_phrases).rstrip(".") + "."
        if mem.has("contact_name") and any(k == "contact_name" for k, _ in changed) and not ack:
            ack = f"Thank you, {mem.get('contact_name')}."
        if bool_noted and not ack:
            ack = "Understood."
        for n in notes:
            ack = (ack + " " if ack else "") + n

        if mem.flags.get("summary_given"):
            if intent in (Intent.GOODBYE, Intent.DENY):
                return AgentReply("Thank you for your time. Our team will review this and follow up. Goodbye.",
                                  end_status="completed", changed=[k for k, _ in changed])
            if not changed and intent == Intent.AFFIRM:
                return AgentReply("Please go ahead; what would you like to add or correct?")
            if changed:
                return AgentReply(f"{ack} Is there anything else you'd like to add or correct?".strip(),
                                  changed=[k for k, _ in changed])
            return AgentReply("Is there anything you'd like to add or correct?")

        q = self._next_prompt(mem)
        if q:
            return AgentReply(" ".join(x for x in (lead.strip(), ack, q) if x), changed=[k for k, _ in changed])
        mem.pending_slot = ADDENDUM
        mem.flags["summary_given"] = True
        note = f" {self.closing_note}" if self.closing_note else ""
        summary_line = f"{self.summary(mem)}{note}"
        # Build the reply without stacking too many sentences together
        prefix = " ".join(x for x in (lead.strip(), ack) if x)
        if prefix:
            return AgentReply(f"{prefix} {summary_line} Anything to add or correct?",
                              changed=[k for k, _ in changed])
        return AgentReply(f"{summary_line} Anything to add or correct?",
                          changed=[k for k, _ in changed])