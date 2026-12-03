import re

from app.agents.base import BaseAgent, Slot
from app.agents.structured import common
from app.intelligence.human_escalation import URGENT_NOTE, is_urgent
from app.schemas.conversation import ManagementExtraction


_MANAGES = re.compile(r"\bmanag(?:e|es|ed|ing)\s+(?:the\s+)?([A-Z][\w&'-]*(?:\s+[A-Z][\w&'-]*){0,5})")


class ManagementAgent(BaseAgent):
    """Talks to owners, facility managers and operators about managed properties."""
    agent_type = "management"
    allowed_transactions = {"property_management"}
    closing_note = "Our team will review this and follow up."
    slots = [
        Slot("contact_name", "name", "May I have your name?", "What should I call you?", "name", required=False),
        Slot("managed_property", "text", "Which property do you manage?", "What is the property called?", "property"),
        Slot("city", "city", "Which city is it in?", "In which city is it?", "city"),
        Slot("occupancy", "text", "What is the current occupancy?", "How much of the property is occupied?", "occupancy", sentence=True),
        Slot("vacant_units", "text", "Are there any vacant units right now?", "Is any space empty at the moment?", "vacant units", sentence=True),
        Slot("maintenance_issue", "text", "Are there any maintenance or tenant issues I should note?",
             "Is anything broken or causing problems?", "issues", required=False, sentence=True),
        Slot("lease_expirations", "text", "Are any leases expiring soon?", "Do any tenants' contracts end soon?",
             "lease expirations", required=False, sentence=True),
        Slot("management_requirement", "text", "What kind of management support are you looking for?",
             "What help do you need with the property?", "management need", required=False, sentence=True),
    ]

    def skip_capture(self, text: str) -> bool:
        return is_urgent(text)

    def extra(self, mem, ex, text, notes) -> None:
        m = _MANAGES.search(text)
        if m and not mem.has("managed_property"):
            mem.set("managed_property", m.group(1).strip())
        if ex.occupancy_pct is not None and not mem.has("occupancy"):
            mem.set("occupancy", f"{ex.occupancy_pct:g}%")
        if is_urgent(text) and not mem.flags.get("urgent"):
            mem.flags["urgent"] = True
            mem.flags["escalation_requested"] = True
            if not mem.has("maintenance_issue"):
                mem.set("maintenance_issue", text.strip()[:200])
            notes.append(URGENT_NOTE)

    def structured(self, mem, contact_type=None) -> ManagementExtraction:
        return ManagementExtraction(
            **common(mem, self, contact_type), managed_property=mem.get("managed_property"), city=mem.get("city"),
            occupancy=mem.get("occupancy"), vacant_units=mem.get("vacant_units"),
            maintenance_issue=mem.get("maintenance_issue"), lease_expirations=mem.get("lease_expirations"),
            management_requirement=mem.get("management_requirement"))
