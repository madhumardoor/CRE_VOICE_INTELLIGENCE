"""Rule-based English entity extraction (Phase 2). Kannada/Hindi and code-switching
are Phase 3. Original numbers and units are preserved; nothing is invented, and
anything not stated stays absent."""
import re
from difflib import get_close_matches
from dataclasses import dataclass, field

NUM = r"\d[\d,]*(?:\.\d+)?"
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
MULT = {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
        "crore": 1e7, "crores": 1e7, "cr": 1e7, "million": 1e6}
CURRENCY = {"₹": "INR", "rs": "INR", "inr": "INR", "rupee": "INR", "rupees": "INR",
            "aed": "AED", "dirham": "AED", "dirhams": "AED", "$": "USD", "usd": "USD",
            "dollar": "USD", "dollars": "USD", "£": "GBP", "gbp": "GBP", "pound": "GBP",
            "pounds": "GBP", "sgd": "SGD"}

CATEGORY_PATTERNS = [  # most specific first
    ("coworking", r"\bco-?working\b|\bco-?work\b|\bshared office\b"),
    ("shopping_complex", r"\bshopping (complex|centre|center|mall)s?\b|\bmalls?\b"),
    ("commercial_land", r"\bcommercial (land|plot)s?\b|\bland\b|\bplots?\b"),
    ("warehouse", r"\bwarehouses?\b|\bgodowns?\b|\bstorage (space|facility)\b"),
    ("industrial", r"\bindustrial\b|\bfactor(y|ies)\b|\bmanufacturing\b"),
    ("hospitality", r"\bresorts?\b|\bhospitality\b"),
    ("hotel", r"\bhotels?\b"),
    ("retail", r"\bretail\b|\bshops?\b|\bshowrooms?\b|\bstores?\b|\bhigh[- ]street\b"),
    ("office", r"\boffices?\b|\boffice space\b"),
]
_CATEGORY_WORDS = {"warehouse": "warehouse", "warehouses": "warehouse", "coworking": "coworking",
                   "industrial": "industrial", "showroom": "retail", "hospitality": "hospitality"}  # typo targets
TRANSACTION_PATTERNS = [
    ("lease", r"\b(leas(e|ing|ed)|rent(al|ing|ed)?|lend(ing)?|let(ting)? out)\b"),
    ("buy", r"\b(buy(ing)?|purchas(e|ing)|acquir(e|ing)|acquisition)\b"),
    ("sell", r"\b(sell(ing)?|sale)\b"),
    ("investment", r"\binvest(ing|ment|or)?\b"),
]
CITIES = {"bengaluru": "Bengaluru", "bangalore": "Bengaluru", "mumbai": "Mumbai", "delhi": "Delhi",
          "gurugram": "Gurugram", "gurgaon": "Gurugram", "noida": "Noida", "hyderabad": "Hyderabad",
          "chennai": "Chennai", "pune": "Pune", "kolkata": "Kolkata", "ahmedabad": "Ahmedabad",
          "hosur": "Hosur", "mysuru": "Mysuru", "mysore": "Mysuru", "dubai": "Dubai",
          "abu dhabi": "Abu Dhabi", "singapore": "Singapore", "london": "London",
          "new york": "New York", "mangaluru": "Mangaluru", "mangalore": "Mangaluru", "hubballi": "Hubballi",
          "hubli": "Hubballi", "belagavi": "Belagavi", "belgaum": "Belagavi", "tumakuru": "Tumakuru",
          "tumkur": "Tumakuru", "shivamogga": "Shivamogga", "shimoga": "Shivamogga", "davangere": "Davangere",
          "ballari": "Ballari", "bellary": "Ballari", "udupi": "Udupi", "coimbatore": "Coimbatore",
          "kochi": "Kochi", "cochin": "Kochi", "thiruvananthapuram": "Thiruvananthapuram",
          "trivandrum": "Thiruvananthapuram", "madurai": "Madurai", "jaipur": "Jaipur", "lucknow": "Lucknow",
          "chandigarh": "Chandigarh", "indore": "Indore", "bhopal": "Bhopal", "nagpur": "Nagpur",
          "surat": "Surat", "vadodara": "Vadodara", "baroda": "Vadodara", "visakhapatnam": "Visakhapatnam",
          "vizag": "Visakhapatnam", "vijayawada": "Vijayawada", "thane": "Thane", "navi mumbai": "Navi Mumbai",
          "nashik": "Nashik", "patna": "Patna", "bhubaneswar": "Bhubaneswar", "ghaziabad": "Ghaziabad",
          "faridabad": "Faridabad", "sharjah": "Sharjah", "doha": "Doha", "riyadh": "Riyadh",
          "manchester": "Manchester", "chicago": "Chicago", "houston": "Houston"}
CITY_COUNTRY = {"Dubai": "UAE", "Abu Dhabi": "UAE", "Sharjah": "UAE", "Doha": "Qatar", "Riyadh": "Saudi Arabia",
                "Manchester": "United Kingdom", "Chicago": "United States", "Houston": "United States", "Singapore": "Singapore", "London": "United Kingdom",
                "New York": "United States"}  # all other known cities are in India
LOCALITIES = {"whitefield": "Bengaluru", "indiranagar": "Bengaluru", "koramangala": "Bengaluru",
              "hsr layout": "Bengaluru", "electronic city": "Bengaluru", "hebbal": "Bengaluru",
              "hoskote": "Bengaluru", "devanahalli": "Bengaluru", "mg road": "Bengaluru",
              "jayanagar": "Bengaluru", "marathahalli": "Bengaluru", "sarjapur": "Bengaluru",
              "yelahanka": "Bengaluru", "bellandur": "Bengaluru", "outer ring road": "Bengaluru",
              "nelamangala": "Bengaluru", "peenya": "Bengaluru", "manyata": "Bengaluru",
              "commercial street": "Bengaluru", "brigade road": "Bengaluru", "cbd": "Bengaluru",
              "yeshwanthpur": "Bengaluru", "mahadevapura": "Bengaluru", "hoodi": "Bengaluru", "itpl": "Bengaluru",
              "brookefield": "Bengaluru", "jp nagar": "Bengaluru", "ashok nagar": "Bengaluru",
              "sarjapur road": "Bengaluru", "jebel ali": "Dubai", "bkc": "Mumbai",
              "andheri": "Mumbai", "hitech city": "Hyderabad", "gachibowli": "Hyderabad"}


LOCALITY_DISPLAY = {"hsr layout": "HSR Layout", "mg road": "MG Road", "bkc": "BKC", "cbd": "CBD",
                    "itpl": "ITPL", "jp nagar": "JP Nagar"}
_TL_BARE = re.compile(rf"\b(?P<n>\d+|{'|'.join(WORDNUM)})\s+(?P<u>days?|weeks?|months?|years?)\b", re.I)


@dataclass
class Extraction:
    property_category: str | None = None
    property_categories: list[str] = field(default_factory=list)
    transaction_type: str | None = None
    negated_transaction: str | None = None
    city: str | None = None
    cities: list[str] = field(default_factory=list)
    city_inferred: bool = False
    locality: str | None = None
    area: dict | None = None
    money: dict | None = None
    timeline: dict | None = None
    building_grade: str | None = None
    contact_name: str | None = None
    commission_pct: float | None = None
    occupancy_pct: float | None = None
    headcount: int | None = None

    FIELDS = ("property_category", "transaction_type", "negated_transaction", "city", "locality", "area", "money",
              "timeline", "building_grade", "contact_name", "commission_pct", "occupancy_pct", "headcount")

    def empty(self) -> bool:
        return not any(getattr(self, f) is not None for f in self.FIELDS)


def _n(s: str) -> float:
    return float(s.replace(",", ""))


def _unit(u: str) -> str:
    u = re.sub(r"[\s.]", "", u.lower())
    if u.startswith(("sqf", "sft", "squaref")):
        return "sqft"
    if u.startswith(("sqm", "squarem")):
        return "sqm"
    return "acre" if u.startswith("acre") else "hectare"


_UNIT = (r"(?P<unit>sq\.?\s?ft\.?|sqft|sft|square\s*f(?:ee|oo)t|sq\.?\s?m(?:tr|eters?|etres?)?\b|sqm|"
         r"square\s*met(?:re|er)s?|acres?|hectares?)")
_AREA = re.compile(
    rf"(?P<a>{NUM})\s*(?P<m1>k|lakh|lac|thousand)?\s*(?:(?:to|-|–|and)\s*(?P<b>{NUM})\s*"
    rf"(?P<m2>k|lakh|lac|thousand)?\s*)?{_UNIT}(?![a-z])", re.I)
_MON_PRE = re.compile(rf"(?<![a-z])(?P<cur>₹|rs\.?|inr|aed|usd|sgd|gbp|\$|£)\s*(?P<n>{NUM})\s*"
                      rf"(?P<m>lakhs?|lacs?|crores?|cr|k|million)?(?![a-z])", re.I)
_MON_SUF = re.compile(rf"(?P<n>{NUM})\s*(?P<m>lakhs?|lacs?|crores?|cr|k|million)?\s*"
                      rf"(?:(?:to|-|–)\s*(?P<n2>{NUM})\s*(?P<m2>lakhs?|lacs?|crores?|cr|k|million)?\s*)?"
                      rf"(?P<cur>rupees?|rs\.?|inr|aed|dirhams?|usd|dollars?|sgd|gbp|pounds?)(?![a-z])", re.I)
_MON_UNIT = re.compile(rf"(?P<n>{NUM})\s*(?P<m>lakhs?|lacs?|crores?|cr)(?![a-z])", re.I)
_MON_PERIOD = re.compile(rf"(?P<n>{NUM})\s*(?P<m>k|thousand)?(?=\s*(?:/|per|a|each)\s*(?:month|mo|year|yr|annum)\b|\s*(?:monthly|yearly|annually)\b)", re.I)
_PER_AREA = re.compile(r"(?:per|/|\ba\b|each)\s*(?P<u>sq\.?\s?ft\.?|sqft|sft|square\s*f(?:ee|oo)t|sq\.?\s?m\b|sqm|"
                       r"square\s*met(?:re|er)s?)|\bpsf\b", re.I)
PERIOD_M = re.compile(r"(?:per|/|\ba\b|each)\s*(?:month|mo)\b|\bmonthly\b|\bpm\b|\bp\.m\.", re.I)
PERIOD_Y = re.compile(r"(?:per|/|\ba\b|each)\s*(?:year|annum|yr)\b|\bannual(?:ly)?\b|\byearly\b|\bpa\b|\bp\.a\.", re.I)
TOTAL = re.compile(r"\b(total|overall|in all|lump ?sum|whole|entire)\b", re.I)
_TL = re.compile(rf"\b(?P<k>within|in|next|over the next|by)\s+(?P<n>\d+|{'|'.join(WORDNUM)})\s+"
                 r"(?P<u>days?|weeks?|months?|years?)\b", re.I)
_URGENT_TL = re.compile(r"\b(immediately|asap|right away|at once|as soon as possible)\b", re.I)
_GRADE = re.compile(r"\b(?:grade|class)\s*-?\s*([abc])\b|\b([abc])\s*-?\s*grade\b", re.I)
_NAME_EXPLICIT = re.compile(r"\b(?:my name is|my name's|name is)\s+([A-Za-z]+)(?:\s+([A-Za-z]+))?", re.I)
_NAME_CAP = re.compile(r"(?i:this is|i am|i'm)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
_NAME_STOP = {"and", "from", "i", "we", "looking", "here", "calling", "with", "at", "not", "interested", "in", "the", "a"}
_HEADCOUNT = re.compile(r"(\d[\d,]*)\s*(?:employees|people|persons|staff|seats|members|pax|workstations|professionals)\b", re.I)
_COMM = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", re.I)
_OCC = re.compile(r"(\d{1,3})\s*(?:%|percent)\s*(?:occupied|occupancy|leased|full)|occupancy\s*(?:is|of|at)?\s*(\d{1,3})\s*(?:%|percent)", re.I)


def parse_period_basis(text: str) -> tuple[str | None, str | None, str | None]:
    """(period, basis, area_unit) found anywhere in `text`."""
    period = "month" if PERIOD_M.search(text) else ("year" if PERIOD_Y.search(text) else None)
    pa = _PER_AREA.search(text)
    basis, unit = (None, None)
    if pa:
        basis, unit = "per_area", _unit(pa.group("u") or "sqft")
    elif TOTAL.search(text):
        basis = "total"
    return period, basis, unit


def _extract_area(text: str):
    m = _AREA.search(text)
    if not m:
        return None, text
    mult = lambda k: MULT.get((k or "").lower(), 1)  # noqa: E731
    a = _n(m.group("a")) * mult(m.group("m1"))
    unit = _unit(m.group("unit"))
    if m.group("b"):
        b = _n(m.group("b")) * mult(m.group("m2") or m.group("m1"))
        lo, hi = sorted((a, b))
        area = {"min": lo, "max": hi, "unit": unit}
    else:
        area = {"value": a, "unit": unit}
    return area, text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]


def _extract_money(text: str) -> dict | None:
    cands = []
    for rx, kind in ((_MON_PRE, "pre"), (_MON_SUF, "suf"), (_MON_UNIT, "unit")):
        for m in rx.finditer(text):
            cands.append((m.start(), -(m.end() - m.start()), kind, m))
    if not cands:
        for m in _MON_PERIOD.finditer(text):
            if _n(m.group("n")) * MULT.get((m.group("m") or "").lower(), 1) >= 1000:  # small numbers are not rents
                cands.append((m.start(), -(m.end() - m.start()), "bare", m))
                break
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1]))
    _, _, kind, m = cands[0]
    cur_raw = (m.groupdict().get("cur") or "").lower().rstrip(".")
    currency = CURRENCY.get(cur_raw, "INR")
    mult = lambda k: MULT.get((k or "").lower(), 1)  # noqa: E731
    value = _n(m.group("n")) * mult(m.group("m"))
    money = {"value": value, "currency": currency, "min": None, "original_text": m.group(0).strip()}
    if kind == "suf" and m.group("n2"):
        upper = _n(m.group("n2")) * mult(m.group("m2") or m.group("m"))
        money["min"], money["value"] = min(value, upper), max(value, upper)
    after = text[m.end(): m.end() + 60]
    before = text[max(0, m.start() - 30): m.start()]
    period, basis, unit = parse_period_basis(after)
    if period is None:
        period = parse_period_basis(before)[0]
    money.update(period=period, basis=basis, area_unit=unit)
    return money


def _extract_timeline(text: str, bare_ok: bool = False) -> dict | None:
    m = _TL.search(text)
    if m:
        n = m.group("n").lower()
        val = int(n) if n.isdigit() else WORDNUM[n]
        kind = "in" if m.group("k").lower() == "in" else "within"
        return {"value": val, "unit": m.group("u").lower().rstrip("s") + "s", "kind": kind}
    if _URGENT_TL.search(text):
        return {"value": 0, "unit": "months", "kind": "immediate"}
    if re.search(r"\bnext\b(?:\s+end\s+of)?\s+month\b", text, re.I):
        return {"value": 1, "unit": "months", "kind": "next_month"}
    if re.search(r"\b(?:by\s+)?(?:the\s+)?end of (?:the |this )?month\b|\bmonth[- ]?end\b|\bthis month\b", text, re.I):
        return {"value": 1, "unit": "months", "kind": "within"}  # by the end of this month = within a month
    if bare_ok and (m := _TL_BARE.search(text)):
        n = m.group("n").lower()
        return {"value": int(n) if n.isdigit() else WORDNUM[n],
                "unit": m.group("u").lower().rstrip("s") + "s", "kind": "within"}
    return None


_NEGATED = re.compile(r"\b(not|no|never|n't|dont|don't|do not|isn't|won't|wasn't)\s+(?:\w+\s+){0,2}$")
_PLACE_ALIAS = {a: a for a in CITIES} | {a: a for a in LOCALITIES}
_PREP_WORD = re.compile(r"\b(?:in|at|near|to|from|around)\s+([a-z]{5,})\b")


def _fuzzy_places(low: str, known: set[str]):
    """Typos such as 'Bnagalore' after a place word ('in', 'near'...). Strict cutoff to avoid false hits."""
    single = [a for a in _PLACE_ALIAS if " " not in a]
    for m in _PREP_WORD.finditer(low):
        w = m.group(1)
        if w in _PLACE_ALIAS:
            continue
        hit = get_close_matches(w, single, n=1, cutoff=0.85)
        if hit and hit[0] not in known:
            yield m.start(1), hit[0]


ex_fuzzy: list[str] = []  # aliases matched by typo tolerance in the current call


def _find_places(low: str):
    found = []  # (position, kind, canonical)
    for alias, canon in CITIES.items():
        for m in re.finditer(rf"\b{re.escape(alias)}\b", low):
            found.append((m.start(), "city", canon))
    for alias in LOCALITIES:
        for m in re.finditer(rf"\b{re.escape(alias)}\b", low):
            found.append((m.start(), "locality", alias))
    exact = {c.lower() for _, _, c in found}
    for pos_, alias in _fuzzy_places(low, exact):
        found.append((pos_, "city" if alias in CITIES else "locality", CITIES.get(alias, alias)))
        ex_fuzzy.append(alias)
    return sorted(found)


def _find_name(text: str) -> str | None:
    m = _NAME_EXPLICIT.search(text)  # "my name is geetha": a typed-in-lowercase name is still a name
    if m and m.group(1).lower() not in _NAME_STOP:
        second = m.group(2) if m.group(2) and m.group(2).lower() not in _NAME_STOP else None
        return " ".join(p.capitalize() for p in (m.group(1), second) if p)
    c = _NAME_CAP.search(text)
    return c.group(1) if c else None


def extract(text: str, timeline_pending: bool = False) -> Extraction:
    ex = Extraction()
    low = text.lower()

    cats = sorted(((m.start(), c) for c, rx in CATEGORY_PATTERNS for m in [re.search(rx, low)] if m))
    seen = []
    for _, c in cats:
        if c not in seen:
            seen.append(c)
    # "office" also matches inside "co-working office"/"shared office": keep specific one only.
    if "coworking" in seen and "office" in seen:
        seen.remove("office")
    if not seen:
        for w in re.findall(r"[a-z]{6,}", low):
            hit = get_close_matches(w, list(_CATEGORY_WORDS), n=1, cutoff=0.85)
            if hit and _CATEGORY_WORDS[hit[0]] not in seen:
                seen.append(_CATEGORY_WORDS[hit[0]])
    ex.property_categories = seen
    ex.property_category = seen[0] if seen else None

    pos = []
    for t, rx in TRANSACTION_PATTERNS:
        for m in re.finditer(rx, low):
            if _NEGATED.search(low[max(0, m.start() - 24): m.start()]):
                ex.negated_transaction = ex.negated_transaction or t  # "not leasing" must never mean leasing
            else:
                pos.append((m.start(), t))
                break
    ex.transaction_type = min(pos)[1] if pos else None

    ex_fuzzy.clear()
    places = _find_places(low)
    for _, kind, canon in places:
        if kind == "city" and canon not in ex.cities:
            ex.cities.append(canon)
    loc = next((c for _, k, c in places if k == "locality"), None)
    if loc:
        ex.locality = LOCALITY_DISPLAY.get(loc, loc.title())
        if not ex.cities:
            ex.cities.append(LOCALITIES[loc])
            ex.city_inferred = True
    ex.city = ex.cities[0] if ex.cities else None
    if ex_fuzzy and ex.city:
        ex.city_inferred = True  # a typo was corrected, so keep it marked as inferred

    ex.area, masked = _extract_area(text)
    ex.money = _extract_money(masked)
    ex.timeline = _extract_timeline(text, bare_ok=timeline_pending)

    g = _GRADE.search(text)
    ex.building_grade = (g.group(1) or g.group(2)).upper() if g else None
    ex.contact_name = _find_name(text)
    if re.search(r"commission|brokerage", low):
        c = _COMM.search(text)
        ex.commission_pct = float(c.group(1)) if c else None
    o = _OCC.search(text)
    ex.occupancy_pct = float(o.group(1) or o.group(2)) if o else None
    hc = _HEADCOUNT.search(text)
    ex.headcount = int(hc.group(1).replace(",", "")) if hc else None
    return ex
