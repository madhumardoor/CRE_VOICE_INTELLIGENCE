from app.agents.base import BaseAgent, Slot
from app.agents.structured import area, common, money, prop_spec
from app.intelligence import formatting as F
from app.schemas.conversation import InventoryExtraction


def _ask_amount(m) -> str:
    return ("What rent are you expecting, and is it per month or per year?"
            if m.get("transaction_type") == "lease" else "What is your expected sale price?")


class InventoryAgent(BaseAgent):
    """Collects supply from owners, developers and operators. Everything it records is
    UNVERIFIED; it never states that availability is confirmed."""
    agent_type = "inventory"
    allowed_transactions = {"lease", "sell"}
    closing_note = ("I've recorded this as unverified information; our team will verify it before "
                    "anything is treated as confirmed availability.")
    slots = [
        Slot("property_category", "category", "What type of property do you have, for example an office, a warehouse, retail or land?",
             "What kind of property is it?", "property type"),
        Slot("transaction_type", "transaction", "Is it available for lease or for sale?", "Do you want to rent it out or sell it?", "transaction"),
        Slot("city", "city", "Which city is the property in?", "In which city is it located?", "city"),
        Slot("locality", "locality", "Which area or locality is it in?", "Which part of the city?", "locality"),
        Slot("property_name", "text", "What is the name of the property or project?", "What is the building or project called?",
             "property name", required=False),
        Slot("available_area", "area", "How much area is available, for example in square feet?", "How much space can be taken?", "available area"),
        Slot("asking_amount", "money", _ask_amount, "What price or rent are you asking?", "asking amount"),
        Slot("availability", "timing", "When will it be available?", "From when can someone take it?", "availability"),
        Slot("listing_authority", "bool", "Are you the owner, or authorised to list this property?",
             "Do you own it, or are you allowed to list it?", "listing authority"),
        Slot("contact_name", "name", "May I have your name?", "What should I call you?", "name", required=False),
        Slot("organization", "text", "Which organisation are you with?", "What is your company's name?", "organisation", required=False),
    ]

    def structured(self, mem, contact_type=None) -> InventoryExtraction:
        spec, inferred = prop_spec(mem)
        av = mem.get("availability")
        return InventoryExtraction(
            **common(mem, self, contact_type), inferred_fields=inferred, property=spec,
            property_name=mem.get("property_name"), available_area=area(mem.get("available_area")),
            asking=money(mem.get("asking_amount")),
            availability=F.describe("availability", av) if av else None,
            listing_authority=mem.get("listing_authority"))
