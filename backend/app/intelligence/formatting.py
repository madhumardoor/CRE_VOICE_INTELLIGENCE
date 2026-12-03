"""Human-readable rendering of structured facts. Original values and units are
preserved; nothing is converted."""
CATEGORY_LABEL = {
    "office": "office space", "warehouse": "warehouse", "industrial": "industrial property",
    "retail": "retail space", "shopping_complex": "shopping complex", "coworking": "co-working space",
    "commercial_land": "commercial land", "hotel": "hotel", "hospitality": "hospitality property",
    "other": "commercial property",
}
TRANSACTION_LABEL = {"lease": "to lease", "buy": "to buy", "sell": "for sale",
                     "investment": "as an investment", "property_management": "for property management"}
UNIT_LABEL = {"sqft": "sq. ft.", "sqm": "sq. m.", "acre": "acres", "hectare": "hectares"}
SYMBOL = {"INR": "₹", "USD": "$", "GBP": "£", "AED": "AED ", "SGD": "S$"}


def _g(v: float) -> str:
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}".rstrip("0").rstrip(".")


def fmt_amount(value: float, currency: str) -> str:
    sym = SYMBOL.get(currency, f"{currency} ")
    if currency == "INR" and value >= 1e7:
        return f"{sym}{value / 1e7:g} crore"
    if currency == "INR" and value >= 1e5:
        return f"{sym}{value / 1e5:g} lakh"
    return f"{sym}{_g(value)}"


def fmt_area(a: dict) -> str:
    u = UNIT_LABEL.get(a.get("unit"), a.get("unit") or "")
    if a.get("value") is not None:
        return f"{_g(a['value'])} {u}".strip()
    return f"{_g(a['min'])} to {_g(a['max'])} {u}".strip()


def fmt_money(m: dict) -> str:
    cur = m.get("currency") or "INR"
    s = fmt_amount(m["value"], cur)
    if m.get("min") is not None:
        s = f"{fmt_amount(m['min'], cur)} to {s}"
    if m.get("basis") == "per_area":
        s += f" per {UNIT_LABEL.get(m.get('area_unit') or 'sqft', 'sq. ft.').rstrip('.').replace('. ', ' ')}"
    if m.get("period"):
        s += f" per {m['period']}"
    return s


def fmt_timeline(t: dict) -> str:
    if t.get("kind") == "immediate":
        return "immediately"
    if t.get("kind") == "next_month":
        return "next month"
    unit = t["unit"] if t["value"] != 1 else t["unit"].rstrip("s")
    return f"in {t['value']} {unit}" if t.get("kind") == "in" else f"within {t['value']} {unit}"


TRANSACTION_PLAIN = {"lease": "lease", "buy": "buy", "sell": "sell", "investment": "investment",
                     "property_management": "property management"}


def describe(key: str, value, plain: bool = False) -> str:
    """Short phrase for one fact, used in acknowledgements and summaries."""
    if value is None:
        return ""
    if key == "property_category":
        return CATEGORY_LABEL.get(value, str(value))
    if key == "transaction_type":
        return (TRANSACTION_PLAIN if plain else TRANSACTION_LABEL).get(value, str(value))
    if key == "headcount":
        return f"{value} people"
    if key in ("area", "available_area"):
        return fmt_area(value)
    if key in ("budget", "asking_amount"):
        return fmt_money(value)
    if key in ("timeline", "availability"):
        return fmt_timeline(value) if isinstance(value, dict) else str(value)
    if key == "building_grade":
        return f"Grade {value}"
    if isinstance(value, list):
        return ", ".join(CATEGORY_LABEL.get(v, str(v)) for v in value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)
