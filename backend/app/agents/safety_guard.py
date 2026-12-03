"""Code-level control around a model-driven orchestrator. Three layers, in this order:

 1. HARD RULES  - opt-out (English + Kannada/Hindi phrases), human request, stop request. Answered by the
                  deterministic rules engine; the model is never asked.
 2. RULES FIRST - if the rules engine fully understands the message (a clear answer to the pending question,
                  a company question, an off-topic redirect...) it answers instantly. Only messages it cannot
                  understand, and anything in Kannada/Hindi script, go to the model. (A CPU-only 8B model takes
                  ~30 s a turn; the rules engine takes milliseconds.)
 3. GROUNDING   - facts the model extracted (property type, transaction, city, locality) must be supported by
                  what the customer actually typed, or they are reverted and the reply is replaced.

Use:  class X(HardRulesFirst, LLMOrchestrator)
Turn layer 2 off with  rules_first = False  (or env CRE_RULES_FIRST=0 via the factory).
"""
import copy
import logging

from app.agents.call_handling import is_voicemail
from app.agents.orchestrator import Orchestrator, SessionState, TurnResult
from app.intelligence.entity_extractor import extract
from app.intelligence.intent_detector import Intent, detect_intent, is_opt_out
from app.intelligence.text_normalizer import normalize_chat

log = logging.getLogger(__name__)
HARD_INTENTS = {Intent.HUMAN_REQUEST, Intent.END_REQUEST}
GROUNDED_KEYS = ("property_category", "transaction_type", "city", "locality")


def needs_hard_rule(text: str) -> bool:
    norm = normalize_chat(text)
    return is_opt_out(norm) or is_voicemail(text) or detect_intent(norm) in HARD_INTENTS


def is_non_latin(text: str) -> bool:
    """Kannada, Hindi, Tamil, ... : the English rules cannot judge these, so the model must see them."""
    return any(c.isalpha() and ord(c) > 0x24F for c in text)


_NOT_UNDERSTOOD = ("Sorry, I didn't quite catch that", "we can come back to that", "not able to continue in",
                   "I'm here to help with commercial real estate enquiries.")


def rules_understood(res: TurnResult) -> bool:
    """False when the rules engine only produced a 'could not understand' style reply. (A bare answer such as
    'Whitefield' has an unknown *domain* but is understood, so the reply text is what we check.)"""
    return not any(marker in res.reply for marker in _NOT_UNDERSTOOD)


def _supported(key: str, value, ex, text: str) -> bool:
    low = text.lower()
    if key == "property_category":
        return value in ex.property_categories
    if key == "transaction_type":
        return value == ex.transaction_type
    if key == "city":
        return value in ex.cities or str(value).lower() in low
    if key == "locality":
        return value == ex.locality or str(value).lower() in low
    return True


class HardRulesFirst:
    rules_first = True

    def _hard_rules_engine(self) -> Orchestrator:
        engine = getattr(self, "_hard_rules_orch", None)
        if engine is None:
            engine = Orchestrator(kb=getattr(self, "kb", None))
            self._hard_rules_orch = engine
        return engine

    # ---- layer 2 ----
    def _try_rules(self, st: SessionState, text: str) -> TurnResult | None:
        trial = copy.deepcopy(st)  # the real state is untouched unless the rules engine fully understood
        res = self._hard_rules_engine().handle(trial, text)
        if not rules_understood(res):
            return None
        st.memory, st.agent_type, st.status = trial.memory, trial.agent_type, trial.status
        hist = st.memory.flags.get("_history")  # keep the model's view of the dialogue complete
        if isinstance(hist, list):
            hist.append({"role": "user", "content": text})
            hist.append({"role": "assistant", "content": res.reply})
        return res

    # ---- layer 3 ----
    def _grounded_model_turn(self, st: SessionState, text: str) -> TurnResult:
        before = copy.deepcopy(st.memory.facts)
        res = super().handle(st, text)
        if getattr(res, "engine", "rules") != "llm" or is_non_latin(text):
            return res
        hist = st.memory.flags.get("_history") or []
        said = " ".join([h["content"] for h in hist if h.get("role") == "user"] + [text])  # everything the caller said so far
        ex, bad = extract(normalize_chat(said)), []
        for key in GROUNDED_KEYS:
            fact = st.memory.facts.get(key)
            old = before.get(key)
            if fact is None or (old is not None and old.value == fact.value):
                continue
            if _supported(key, fact.value, ex, said):
                continue
            bad.append(key)
            if old is not None:
                st.memory.facts[key] = old
            else:
                st.memory.facts.pop(key)
        if bad:
            log.warning("model extracted facts the customer did not state: %s; reverted", bad)
            st.memory.flags.setdefault("ungrounded", []).extend(bad)
            ask = self._hard_rules_engine()._reask(st)
            res.reply = ("Sorry, I want to be sure I have that right. " + ask).strip() if ask else \
                "Sorry, I want to be sure I have that right. Could you tell me that again?"
            res.guardrail_violations = list(res.guardrail_violations) + ["ungrounded_fact:" + ",".join(bad)]
            res.note = "grounding_reverted"
            hist = st.memory.flags.get("_history")
            if isinstance(hist, list) and hist and hist[-1].get("role") == "assistant":
                hist[-1]["content"] = res.reply
        return res

    def handle(self, st: SessionState, text: str) -> TurnResult:
        if st.status != "active":
            return super().handle(st, text)
        if needs_hard_rule(text):  # layer 1
            res = self._hard_rules_engine().handle(st, text)
            res.note = "hard_rule"
            return res
        if self.rules_first and not is_non_latin(text):  # layer 2
            res = self._try_rules(st, text)
            if res is not None:
                res.note = "rules_first"
                return res
        return self._grounded_model_turn(st, text)  # layer 3
