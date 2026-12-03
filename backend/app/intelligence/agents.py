"""The four conversation agents (Phase 2). They are slot-filling agents driven by rules:

  requirement  tenants and buyers looking for space
  inventory    owners, sellers, developers and operators offering space
  broker       brokers with a client requirement or a listing
  investor     investors looking for opportunities

Each agent decides what is still missing and what to ask next, reads the collected facts
back for confirmation, and produces a structured record shaped like the Phase 1 tables.
Agents never promise availability, prices, commission or partnerships, and inventory they
collect is always recorded as unverified."""
from app.intelligence.entity_extractor import CITY_COUNTRY, Extraction
from app.intelligence.formatting import (category_label, fmt_area, fmt_money, fmt_timeline,
                                         timeline_to_months, UNIT_PER)
from app.intelligence.memory import ConversationState

MAX_ASKS = 2          # a required question is asked at most this many times, then skipped
OPTIONAL_ASKS = 1


class BaseAgent:
    key = ""
    label = ""
    opener = ""
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    accepted_tx: tuple[str, ...] = ()
    default_tx: str | None = None
    questions: dict[str, str] = {}

    # ---- slot bookkeeping -------------------------------------------------
    @staticmethod
    def filled(state: ConversationState, key: str) -> bool:
        s = state.slots
        return bool({
            "category": s.get("property_category"),
            "transaction": s.get("transaction_type"),
            "location": s.get("city") or s.get("location_text"),
            "size": (s.get("area") or {}).get("unit"),
            "budget": s.get("money"),
            "timeline": s.get("timeline"),
            "name": s.get("contact_name"),
            "focus": s.get("broker_focus"),
        }.get(key))

    def transaction(self, state: ConversationState) -> str | None:
        return state.slots.get("transaction_type") or self.default_tx

    def absorb(self, state: ConversationState, ex: Extraction) -> list[str]:
        """Merge what the caller just said into the slots. A new value replaces an old one
        (the caller is correcting themselves). Returns the slots that changed."""
        s, changed = state.slots, []

        def put(k, v):
            if v is not None and s.get(k) != v:
                s[k] = v
                changed.append(k)

        put("property_category", ex.property_category)
        if len(ex.property_categories) > 1:
            put("property_categories", ex.property_categories)
        elif ex.property_category:
            s.pop("property_categories", None)
        if ex.transaction_type and (not self.accepted_tx or ex.transaction_type in self.accepted_tx):
            put("transaction_type", ex.transaction_type)
        if ex.city:
            put("city", ex.city)
            s.pop("location_text", None)
            if len(ex.cities) > 1 or s.get("cities"):
                s["cities"] = list(dict.fromkeys([*(s.get("cities") or []), *ex.cities]))
        put("locality", ex.locality)
        if ex.area and ex.area.get("unit"):
            put("area", ex.area)
        put("money", ex.money)
        put("timeline", ex.timeline)
        put("building_grade", ex.building_grade)
        put("contact_name", ex.contact_name)
        put("commission_pct", ex.commission_pct)
        put("occupancy_pct", ex.occupancy_pct)
        return changed

    def money_gap(self, state: ConversationState) -> str | None:
        """Lease amounts need a period (month|year) and a basis (total|per_area); Phase 1
        never assumes either, so the agent asks."""
        money = state.slots.get("money")
        if not money or self.transaction(state) != "lease":
            return None
        if not money.get("period"):
            return "money_period"
        if not money.get("basis"):
            return "money_basis"
        return None

    # ---- questions --------------------------------------------------------
    def ask_text(self, key: str, state: ConversationState) -> str:
        if key == "money_basis":
            unit = (state.slots.get("area") or {}).get("unit") or "sqft"
            return f"Is that a total amount, or {UNIT_PER.get(unit, 'per sq ft')}?"
        if key == "money_period":
            return "Is that amount per month or per year?"
        if key == "size" and state.slots.get("property_category") == "commercial_land":
            return "How large is the plot? Please include the unit, for example acres or square feet."
        return self.questions[key]

    def next_question(self, state: ConversationState) -> tuple[str, str] | None:
        """The next thing to ask, or None when nothing more is needed. A question that has
        already been asked its limit is dropped and recorded as not provided."""
        order: list[tuple[str, int]] = []
        for k in self.required:
            order.append((k, MAX_ASKS))
            if k == "budget":
                order.append(("__gap__", MAX_ASKS))
        order += [(k, OPTIONAL_ASKS) for k in self.optional]
        for key, limit in order:
            if key == "__gap__":
                key = self.money_gap(state)
                if not key:
                    continue
            elif self.filled(state, key):
                continue
            if key in state.skipped:
                continue
            if state.ask_counts.get(key, 0) >= limit:
                state.skipped.append(key)
                continue
            return key, self.ask_text(key, state)
        return None

    # ---- read-back and results -------------------------------------------
    @staticmethod
    def location(state: ConversationState) -> str | None:
        s = state.slots
        if s.get("city") and s.get("locality"):
            return f"{s['locality']}, {s['city']}"
        return s.get("locality") or s.get("city") or s.get("location_text")

    @staticmethod
    def what(state: ConversationState) -> str:
        s = state.slots
        cats = s.get("property_categories") or ([s["property_category"]] if s.get("property_category") else [])
        label = " and ".join(category_label(c) for c in cats) if cats else "property"
        if s.get("building_grade") and len(cats) == 1:
            label = f"Grade {s['building_grade']} {label}"
        area = fmt_area(s.get("area"))
        return f"{area} of {label}" if area else label

    def summary(self, state: ConversationState) -> str:
        raise NotImplementedError

    def confirmation(self, state: ConversationState) -> str:
        return f"Let me confirm: {self.summary(state)} Is that right?"

    def closing(self, state: ConversationState) -> str:
        name = state.slots.get("contact_name")
        thanks = f"Thank you, {name}." if name else "Thank you."
        return (f"{thanks} I've noted this for our team, and they will review it and get in touch. "
                "I can't confirm availability or terms myself, so they will take that forward with you.")

    def needs_review(self, state: ConversationState) -> list[str]:
        s, notes = state.slots, []
        money, area = s.get("money"), s.get("area")
        if money and money.get("currency_assumed"):
            notes.append(f"currency assumed to be {money['currency']}; not stated by the caller")
        if area and area.get("unit_assumed"):
            notes.append(f"area unit assumed to be {area['unit']}; not stated by the caller")
        if s.get("location_text") and not s.get("city"):
            notes.append(f"location '{s['location_text']}' not matched to a known city")
        if s.get("timeline", {}) and s["timeline"].get("kind") == "free_text":
            notes.append("timeline given in free text and not converted")
        for k in ("money_period", "money_basis"):
            if k in state.skipped:
                notes.append(f"{k.replace('_', ' ')} not provided")
        if self.money_gap(state) and not notes:
            notes.append("rent period/basis incomplete")
        missing = [k for k in self.required if not self.filled(state, k) and k in state.skipped]
        if missing:
            notes.append("not provided: " + ", ".join(missing))
        return notes

    def record(self, state: ConversationState) -> dict | None:
        return None

    def build_result(self, state: ConversationState) -> dict:
        return {"role": self.key, "status": "complete", "summary": self.summary(state),
                "slots": dict(state.slots), "not_provided": list(state.skipped),
                "needs_review": self.needs_review(state), "record": self.record(state)}

    # ---- shared record helpers -------------------------------------------
    @staticmethod
    def _money_fields(money: dict | None) -> dict:
        if not money:
            return {}
        return {"amount_max": money["value"], "amount_min": money.get("min"), "currency": money.get("currency"),
                "basis": money.get("basis"), "period": money.get("period"),
                "price_area_unit": money.get("area_unit"), "original_text": money.get("original_text")}


class RequirementAgent(BaseAgent):
    key, label = "requirement", "property requirement"
    opener = "I can help with your commercial property requirement."
    required = ("category", "transaction", "location", "size", "budget", "timeline")
    optional = ("name",)
    accepted_tx = ("lease", "buy")
    questions = {
        "category": "What type of property are you looking for, for example an office, a warehouse or retail space?",
        "transaction": "Are you looking to lease or to buy?",
        "location": "Which city or area are you considering?",
        "size": "How much space do you need? Please include the unit, for example square feet.",
        "budget": "What budget do you have in mind?",
        "timeline": "How soon do you need it?",
        "name": "May I have your name, so our team knows who to contact?",
    }

    def summary(self, state):
        tx, s = self.transaction(state), state.slots
        verb = {"lease": "to lease", "buy": "to buy"}.get(tx)
        text = f"you are looking {verb} {self.what(state)}" if verb else f"you are looking for {self.what(state)}"
        if loc := self.location(state):
            text += f" in {loc}"
        if money := fmt_money(s.get("money")):
            text += f", with a budget of {money}"
        if tl := fmt_timeline(s.get("timeline")):
            text += f", {tl}"
        return text + "."

    def record(self, state):
        """Shaped like the Phase 1 RequirementCreate payload (contact_id is added by the caller).
        None when Phase 1 could not store it (no category or no lease/buy)."""
        s, tx = state.slots, self.transaction(state)
        if not s.get("property_category") or tx not in ("lease", "buy"):
            return None
        rec = {"category": s["property_category"], "transaction_type": tx,
               "country": CITY_COUNTRY.get(s.get("city"), "India") if s.get("city") else None,
               "city": s.get("city"), "locality": s.get("locality"),
               "building_grade": s.get("building_grade"), "preferred_language": state.language,
               "possession_within_months": timeline_to_months(s.get("timeline"))}
        attrs = {}
        if area := s.get("area"):
            rec["area_unit"] = area["unit"]
            rec["area_min"] = area.get("min", area.get("value"))
            rec["area_max"] = area.get("max", area.get("value"))
            if "value" in area:
                attrs["area_stated"] = "single figure"
        if money := s.get("money"):
            rec["currency"] = money.get("currency")
            rec["budget_min"], rec["budget_max"] = money.get("min"), money["value"]
            rec["budget_basis"] = money.get("basis")
            rec["budget_period"] = money.get("period") if tx == "lease" else None
            attrs["budget_original_text"] = money.get("original_text")
            if money.get("area_unit"):
                attrs["budget_area_unit"] = money["area_unit"]
        if s.get("timeline"):
            attrs["timeline"] = s["timeline"]
        if s.get("location_text"):
            attrs["location_text"] = s["location_text"]
        rec["attributes"] = attrs or None
        return rec


class InventoryAgent(BaseAgent):
    key, label = "inventory", "property listing"
    opener = "I can help you list your property with our team."
    required = ("category", "transaction", "location", "size", "budget", "timeline")
    optional = ("name",)
    accepted_tx = ("lease", "sell")
    questions = {
        "category": "What type of property do you have, for example an office, a warehouse or retail space?",
        "transaction": "Is it available to lease, or for sale?",
        "location": "Which city and area is it in?",
        "size": "How much space is available? Please include the unit, for example square feet.",
        "budget": "What rent or price are you expecting?",
        "timeline": "From when would it be available?",
        "name": "May I have your name, so our team knows who to contact?",
    }

    def summary(self, state):
        tx, s = self.transaction(state), state.slots
        verb = {"lease": "to lease out", "sell": "to sell"}.get(tx, "to offer")
        text = f"you have {self.what(state)}"
        if loc := self.location(state):
            text += f" in {loc}"
        text += f" {verb}"
        if money := fmt_money(s.get("money")):
            text += f", at {money}"
        if tl := fmt_timeline(s.get("timeline")):
            text += f", available {tl}"
        return text + "."

    def confirmation(self, state):
        return (f"Let me confirm: {self.summary(state)} I'll note this as unverified until our team "
                "checks it. Is that right?")

    def closing(self, state):
        name = state.slots.get("contact_name")
        thanks = f"Thank you, {name}." if name else "Thank you."
        return (f"{thanks} I've noted your property as unverified. Our team will check the details with "
                "you before it is shown to anyone, and they will get in touch.")

    def record(self, state):
        """A draft only: Phase 1 inventory needs a property_id, which the team creates on
        verification. `verified` is always False."""
        s, tx = state.slots, self.transaction(state)
        prop = {"category": s.get("property_category"), "city": s.get("city"), "locality": s.get("locality"),
                "country": CITY_COUNTRY.get(s.get("city"), "India") if s.get("city") else None,
                "building_grade": s.get("building_grade")}
        inv = {"transaction_type": tx if tx in ("lease", "sell") else None, "verified": False,
               "source": "ai_conversation", "availability": s.get("timeline")}
        if area := s.get("area"):
            inv["available_area"] = area.get("max", area.get("value"))
            inv["area_unit"] = area["unit"]
        if money := s.get("money"):
            inv["currency"] = money.get("currency")
            if tx == "sell":
                inv["asking_price"] = money["value"]
            else:
                inv.update(asking_rent=money["value"], rent_basis=money.get("basis"),
                           rent_period=money.get("period"))
            inv["price_original_text"] = money.get("original_text")
        if s.get("occupancy_pct") is not None:
            prop["occupancy_pct"] = s["occupancy_pct"]
        return {"property": prop, "inventory": inv}


class InvestorAgent(BaseAgent):
    key, label = "investor", "investment enquiry"
    opener = "I can note your investment interest for our team."
    required = ("category", "location", "budget")
    optional = ("timeline", "name")
    accepted_tx = ("investment", "buy")
    default_tx = "investment"
    questions = {
        "category": "Which type of property are you interested in investing in, for example offices, warehouses or retail?",
        "location": "Which cities or areas interest you?",
        "budget": "What investment amount do you have in mind?",
        "timeline": "What is your timeline for investing?",
        "name": "May I have your name, so our team knows who to contact?",
    }

    def summary(self, state):
        s = state.slots
        text = f"you are interested in investing in {self.what(state)}"
        if cities := s.get("cities"):
            text += f" in {', '.join(cities)}"
        elif loc := self.location(state):
            text += f" in {loc}"
        if money := fmt_money(s.get("money")):
            text += f", with an investment amount of {money}"
        if tl := fmt_timeline(s.get("timeline")):
            text += f", {tl}"
        return text + "."

    def record(self, state):
        s = state.slots
        return {"category": s.get("property_category"), "cities": s.get("cities") or ([s["city"]] if s.get("city") else []),
                "locality": s.get("locality"), **self._money_fields(s.get("money")),
                "timeline": s.get("timeline"), "possession_within_months": timeline_to_months(s.get("timeline"))}


class BrokerAgent(BaseAgent):
    key, label = "broker", "broker enquiry"
    opener = "I can note your enquiry for our team."
    required = ("focus", "category", "location")
    optional = ("size", "name")
    questions = {
        "focus": "Are you reaching out with a client requirement, or with a property listing?",
        "category": "What type of property is it?",
        "location": "Which city or area?",
        "size": "Roughly how much space? Please include the unit, for example square feet.",
        "name": "May I have your name, so our team knows who to contact?",
    }
    FOCUS_TEXT = {"client_requirement": "a client requirement", "listing": "a property listing"}

    def summary(self, state):
        s = state.slots
        text = f"you have {self.FOCUS_TEXT.get(s.get('broker_focus'), 'an enquiry')} for {self.what(state)}"
        if loc := self.location(state):
            text += f" in {loc}"
        return text + "."

    def closing(self, state):
        base = super().closing(state)
        return base + " Commission and partnership terms are discussed directly by our team."

    def record(self, state):
        s = state.slots
        return {"focus": s.get("broker_focus"), "category": s.get("property_category"), "city": s.get("city"),
                "locality": s.get("locality"), "area": s.get("area"), "contact_name": s.get("contact_name"),
                "stated_commission_pct": s.get("commission_pct"),
                "note": "Commission is the caller's stated expectation only; nothing was agreed."}


AGENTS: dict[str, BaseAgent] = {a.key: a for a in (RequirementAgent(), InventoryAgent(),
                                                   InvestorAgent(), BrokerAgent())}
