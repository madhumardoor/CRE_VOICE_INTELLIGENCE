"""Inventory agent variant for co-working operators and managed-office providers.

The rules engine uses these slots instead of the generic inventory slots.
Seat numbers go into `notes` because the DB schema has no seat columns.
"""
from app.agents.base import BaseAgent, Slot
from app.agents.structured import common
from app.intelligence import formatting as F
from app.schemas.conversation import InventoryExtraction


class CoworkingInventoryAgent(BaseAgent):
    """Collects seat/space inventory from co-working operators and managed-office providers."""

    agent_type = "coworking_inventory"
    allowed_transactions = {"lease"}
    closing_note = (
        "I've noted those details as unverified; our team will confirm and reach out to you with client enquiries."
    )

    # Slots asked in order. We collect data conversationally; numbers go into notes.
    slots = [
        Slot(
            "organization",
            "text",
            "What is the name of your centre or brand?",
            "What should I call your centre?",
            "centre or brand name",
        ),
        Slot(
            "city",
            "city",
            "Which city is the centre in?",
            "In which city?",
            "city",
        ),
        Slot(
            "locality",
            "locality",
            "Which area or locality is it in?",
            "Which part of the city?",
            "locality",
        ),
        # Seat counts are stored in `notes`; we use a free-text slot so the agent
        # just records whatever number the caller says.
        Slot(
            "notes",
            "text",
            "How many seats do you have in total, and roughly how many are vacant right now?",
            "How many seats in total and how many free?",
            "seat count and vacancy",
        ),
        Slot(
            "asking_amount",
            "money",
            "What is the price per seat per month — roughly?",
            "What do you charge per seat per month?",
            "price per seat",
            required=False,
        ),
        Slot(
            "availability",
            "timing",
            "From when are the vacant seats available?",
            "When can someone move in?",
            "availability",
            required=False,
        ),
        Slot(
            "contact_name",
            "name",
            "May I have your name?",
            "What should I call you?",
            "name",
            required=False,
        ),
    ]

    def structured(self, mem, contact_type=None) -> InventoryExtraction:
        from app.agents.structured import money, prop_spec

        av = mem.get("availability")
        # Store category in memory so prop_spec can read it
        if not mem.has("property_category"):
            cat = "co-working" if (contact_type or "").startswith("co") else "managed_office"
            mem.set("property_category", cat, source="inferred")
        if not mem.has("transaction_type"):
            mem.set("transaction_type", "lease", source="inferred")
        spec, inferred = prop_spec(mem)
        return InventoryExtraction(
            **common(mem, self, contact_type),
            inferred_fields=inferred,
            property=spec,
            property_name=mem.get("organization"),
            available_area=None,
            asking=money(mem.get("asking_amount")),
            availability=F.describe("availability", av) if av else None,
            listing_authority=True,  # operator IS the authority
        )
