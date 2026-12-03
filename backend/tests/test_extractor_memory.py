import pytest

from app.intelligence.conversation_memory import ConversationMemory
from app.intelligence.entity_extractor import extract


def test_full_requirement_sentence():
    e = extract("I need 30,000 sq ft office space in Whitefield to lease, 100 rupees per sq ft per month, within 3 months")
    assert (e.property_category, e.transaction_type, e.locality, e.city) == ("office", "lease", "Whitefield", "Bengaluru")
    assert e.city_inferred is True
    assert e.area == {"value": 30000.0, "unit": "sqft"}
    assert e.money["value"] == 100 and e.money["basis"] == "per_area" and e.money["period"] == "month"
    assert e.timeline == {"value": 3, "unit": "months", "kind": "within"}


def test_monthly_vs_annual_never_confused():
    assert extract("₹100/sq. ft./month").money["period"] == "month"
    assert extract("₹100 per sq ft per year").money["period"] == "year"
    assert extract("80 rupees per square feet").money["period"] is None  # must be asked, not assumed


def test_lakh_crore_and_total():
    m = extract("My budget is 25 lakhs per month").money
    assert m["value"] == 2_500_000 and m["period"] == "month" and m["basis"] is None
    assert extract("45 crore").money["value"] == 450_000_000


def test_area_variants():
    assert extract("50k sqft").area["value"] == 50000
    assert extract("1 lakh sq ft").area["value"] == 100000
    assert extract("1,00,000 square feet").area["value"] == 100000
    assert extract("between 30000 and 40000 sqft").area == {"min": 30000.0, "max": 40000.0, "unit": "sqft"}
    assert extract("5 acres").area == {"value": 5.0, "unit": "acre"}
    assert extract("20000 sqm").area["unit"] == "sqm"


def test_area_not_mistaken_for_money_and_vice_versa():
    e = extract("100 rupees per sq ft")
    assert e.area is None and e.money["value"] == 100


def test_currencies():
    assert extract("AED 45 per sqm per year").money["currency"] == "AED"
    assert extract("$20 per sq ft per month").money["currency"] == "USD"


def test_unknown_stays_none():
    e = extract("I'm looking for something nice")
    assert e.empty()


def test_categories():
    assert extract("co-working space").property_category == "coworking"
    assert extract("a godown").property_category == "warehouse"
    assert extract("a shopping mall").property_category == "shopping_complex"
    assert extract("warehouse and office").property_categories == ["warehouse", "office"]


def test_bare_timeline_only_when_pending():
    assert extract("three months").timeline is None
    assert extract("three months", timeline_pending=True).timeline["value"] == 3


def test_name():
    assert extract("my name is Rahul Sharma").contact_name == "Rahul Sharma"
    assert extract("I am looking for an office").contact_name is None


def test_memory_corrections_preserved():
    m = ConversationMemory()
    m.turn = 1
    assert m.set("area", {"value": 30000}) == "new"
    m.turn = 2
    assert m.set("area", {"value": 40000}) == "changed"
    assert m.set("area", {"value": 40000}) == "same"
    assert m.facts["area"].history[0]["value"] == {"value": 30000}
    assert m.corrections() == [{"field": "area", "previous": {"value": 30000}, "current": {"value": 40000}}]


def test_stated_not_overwritten_by_inferred():
    m = ConversationMemory()
    m.set("city", "Mumbai", "stated")
    assert m.set("city", "Bengaluru", "inferred") == "same" and m.get("city") == "Mumbai"
    m.set("locality", "x", "inferred")
    assert m.set("locality", "x", "stated") == "same" and not m.is_inferred("locality")
