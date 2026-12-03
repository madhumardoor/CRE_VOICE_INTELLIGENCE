from app.agents.base import BaseAgent, Slot
from app.agents.structured import area, common, money, prop_spec, timeline
from app.schemas.conversation import RequirementExtraction


class RequirementAgent(BaseAgent):
    """Collects commercial property requirements from tenants, buyers and investors."""
    agent_type = "requirement"
    allowed_transactions = {"lease", "buy", "investment"}
    closing_note = "Our team will review this and follow up with suitable options."
    slots = [
        Slot("property_category", "category", "What type of commercial property are you looking for, for example office space, a warehouse, retail or land?",
             "Just tell me the kind of space, like an office, a shop or a warehouse.", "property type"),
        Slot("transaction_type", "transaction", "Are you looking to lease, or to buy?",
             "Do you want to rent the space, or buy it?", "transaction"),
        Slot("city", "city", "Which city are you considering?", "Which city should the property be in?", "city"),
        Slot("locality", "locality", "Do you have a preferred area or locality?", "Is there a particular area you prefer?",
             "locality", required=False),
        Slot("headcount", "headcount", "How many people will use the space?", "How many people will work there?",
             "team size", required=False, when=lambda m: False),  # captured when mentioned, never asked
        Slot("area", "area", lambda m: (f"You mentioned {m.get('headcount')} people. Do you have an area in mind in square "
                                        "feet, or would you like our team to estimate it?") if m.has("headcount")
             else "Roughly how much area do you need, for example in square feet?",
             "About how big should the space be?", "required area"),
        Slot("budget", "money", "What is your budget, and is it per month or per year?",
             "How much are you planning to spend?", "budget"),
        Slot("timeline", "timeline", "By when do you need possession?", "When do you need to move in?", "timeline"),
        Slot("building_grade", "grade", "Do you have a preferred building grade, such as Grade A?",
             "Do you want a premium (Grade A) building?", "building grade", required=False,
             when=lambda m: m.get("property_category") in ("office", "coworking")),
        Slot("site_visit_interest", "bool", "Would you be interested in a site visit once we have suitable options?",
             "Would you like to visit some options?", "site visit interest", required=False),
        Slot("contact_name", "name", "May I have your name?", "What should I call you?", "name", required=False),
        Slot("organization", "text", "Which organisation are you with?", "What is your company's name?",
             "organisation", required=False),
    ]

    def structured(self, mem, contact_type=None) -> RequirementExtraction:
        spec, inferred = prop_spec(mem)
        return RequirementExtraction(
            **common(mem, self, contact_type), inferred_fields=inferred, property_requirement=spec,
            area=area(mem.get("area")), budget=money(mem.get("budget")), timeline=timeline(mem.get("timeline")),
            site_visit_interest=mem.get("site_visit_interest"), headcount=mem.get("headcount"),
            site_visit_preference=mem.get("site_visit_preference"))
