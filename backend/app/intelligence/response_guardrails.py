"""Validation of every outgoing message (spec: 'implement domain enforcement in
code and response validation, not only system prompts'). Whatever produced the
text (templates or a future LLM), it must pass these checks or it is replaced."""
import re
from dataclasses import dataclass, field

REDIRECT = ("I'm here to assist with commercial real estate enquiries. I can help with office spaces, "
            "warehouses, retail properties, leasing and commercial property opportunities.")
SAFE_FALLBACK = "I want to be sure I get this right. I'll arrange for our team to follow up with you on that."
MAX_LEN = 700

_FORBIDDEN = [
    ("claims_to_be_human", r"\b(i am|i'm|i’m) (a )?(real )?(human|person|man|woman)\b|\bas a human\b"),
    ("guarantee", r"\bguarantee(d|s)?\b"),
    ("commission_promise", r"\b(we|i)('ll| will| can| shall)\s+(pay|offer|give|agree|confirm)\b.{0,40}\b(commission|brokerage|revenue[- ]shar\w*|partnership)\b|"
                           r"\b(commission|brokerage) (is|will be|has been) (confirmed|guaranteed|agreed|fixed)\b"),
    ("confirmed_availability", r"\b(definitely|confirmed|currently|now) (available|vacant)\b|\bis available now\b|"
                               r"\bavailability is confirmed\b"),
]
_FORBIDDEN_RX = [(n, re.compile(rx, re.I)) for n, rx in _FORBIDDEN]
_OFF_TOPIC_LEAK = re.compile(r"\b(cricket|football|election|movie|python|javascript|bitcoin|recipe|"
                             r"medicine|horoscope)\b", re.I)


@dataclass
class GuardrailResult:
    ok: bool
    text: str
    violations: list[str] = field(default_factory=list)


def validate_response(text: str, *, domain: str | None = None) -> GuardrailResult:
    v = []
    if not text or not text.strip():
        v.append("empty")
    elif len(text) > MAX_LEN:
        v.append("too_long")
    else:
        for name, rx in _FORBIDDEN_RX:
            if rx.search(text):
                v.append(name)
        if _OFF_TOPIC_LEAK.search(text):
            v.append("off_topic_content")
        if domain == "off_topic" and not text.startswith(REDIRECT):
            v.append("off_topic_not_redirected")
    return GuardrailResult(ok=not v, text=text if not v else SAFE_FALLBACK, violations=v)
