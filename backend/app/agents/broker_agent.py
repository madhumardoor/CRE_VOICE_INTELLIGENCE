import re

from app.agents.base import BaseAgent, Slot
from app.agents.structured import common
from app.schemas.conversation import BrokerExtraction

DISCLAIMER = ("I can't confirm commission or partnership terms myself, but I'll note this for our team to discuss with you.")
_TERMS = re.compile(r"\b(commission|brokerage|revenue[- ]shar\w*|partnership terms|payout|fee)\b", re.I)


class BrokerAgent(BaseAgent):
    """Builds broker relationships. Never promises commissions, mandates or partnerships."""
    agent_type = "broker"
    allowed_transactions = set()
    closing_note = "Any commission or partnership terms will be discussed by our team; I can't confirm them."
    slots = [
        Slot("contact_name", "name", "May I have your name?", "What should I call you?", "name", required=False),
        Slot("brokerage_company", "text", "Which company are you with?", "What is your company's name?", "company"),
        Slot("operating_cities", "city", "Which cities do you operate in?", "In which cities do you work?", "operating cities", multi=True),
        Slot("specializations", "category", "Which property types do you specialise in?", "Which kinds of property do you mostly deal with?",
             "specialisation", multi=True),
        Slot("has_active_listings", "bool", "Do you currently have active listings?", "Do you have properties listed right now?", "active listings"),
        Slot("has_client_requirements", "bool", "Do you have clients with current requirements?", "Do any of your clients need space right now?",
             "client requirements"),
        Slot("exclusive_mandate", "bool", "Do any of your listings come with an exclusive mandate?",
             "Are you the only one allowed to market any of your properties?", "exclusive mandate", required=False),
        Slot("collaboration_interest", "bool", "Would you be interested in collaborating with our team?",
             "Would you like to work together with us?", "collaboration interest"),
    ]

    def owns_question(self, text: str) -> bool:
        return bool(_TERMS.search(text))

    def skip_capture(self, text: str) -> bool:
        return bool(_TERMS.search(text))

    def extra(self, mem, ex, text, notes) -> None:
        if ex.commission_pct is not None:
            mem.set("commission_expectation_pct", ex.commission_pct)
        if (ex.commission_pct is not None or _TERMS.search(text)) and not mem.flags.get("terms_disclaimer_given"):
            mem.flags["terms_disclaimer_given"] = True
            notes.append(DISCLAIMER)

    def structured(self, mem, contact_type=None) -> BrokerExtraction:
        return BrokerExtraction(
            **common(mem, self, contact_type), brokerage_company=mem.get("brokerage_company"),
            operating_cities=mem.get("operating_cities") or [], specializations=mem.get("specializations") or [],
            has_active_listings=mem.get("has_active_listings"), has_client_requirements=mem.get("has_client_requirements"),
            exclusive_mandate=mem.get("exclusive_mandate"), collaboration_interest=mem.get("collaboration_interest"),
            commission_expectation_pct=mem.get("commission_expectation_pct"))
