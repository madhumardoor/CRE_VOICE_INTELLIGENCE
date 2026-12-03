"""A caller who says the whole address at once ("adugodi koramangala bangalore") must have all of it noted."""
import pytest

from app.agents.orchestrator import Orchestrator, SessionState
from app.intelligence.entity_extractor import extract
from tests.test_llm_orchestrator import start, turn


@pytest.mark.parametrize("text, locality, address", [
    ("adugodi koramangala bangalore", "Adugodi Koramangala", "Adugodi Koramangala Bangalore"),
    ("Adugodi, Koramangala, Bangalore", "Adugodi Koramangala", "Adugodi Koramangala Bangalore"),
    ("we are at 80 feet road adugodi koramangala bangalore 560095", "80 Feet Road Adugodi Koramangala",
     "80 Feet Road Adugodi Koramangala Bangalore 560095"),
    ("it's in koramangala 4th block bangalore", "Koramangala 4th Block", "Koramangala 4th Block Bangalore"),
    ("I want office in adugodi bangalore", "Adugodi", "Adugodi Bangalore"),
    ("whitefield bangalore 560066", "Whitefield", "Whitefield Bangalore 560066"),
])
def test_whole_address_is_kept(text, locality, address):
    ex = extract(text)
    assert ex.city == "Bengaluru" and ex.locality == locality and ex.address == address


@pytest.mark.parametrize("text", [
    "koramangala bangalore", "office space in koramangala", "need space bangalore", "I need an office space in bangalore",
    "5000 sq ft koramangala bangalore", "ready to move whitefield bangalore", "hello, whitefield",
    "I have a centre in indiranagar and whitefield", "looking for 50 seats bangalore", "mg road",
])
def test_nothing_extra_is_invented_when_only_known_places_are_named(text):
    assert extract(text).address is None


def test_unknown_area_words_are_not_swallowed_from_the_rest_of_the_sentence():
    ex = extract("5000 sq ft koramangala bangalore")
    assert ex.locality == "Koramangala" and ex.area["value"] == 5000
    assert extract("ready to move whitefield bangalore").locality == "Whitefield"


def _run(*msgs):
    orch = Orchestrator()
    st = SessionState()
    orch.opening_message(st)
    for m in msgs:
        orch.handle(st, m)
    return st.memory


def test_rules_engine_notes_the_full_address_when_asked_for_the_area():
    m = _run("hello", "i have space to rent it out", "retail", "Bangalore", "adugodi koramangala bangalore")
    assert m.get("locality") == "Adugodi Koramangala"
    assert m.get("address") == "Adugodi Koramangala Bangalore"
    assert m.get("city") == "Bengaluru"


def test_rules_engine_notes_the_address_when_it_comes_with_everything_else():
    m = _run("hello", "i have a retail space to lease at 80 feet road adugodi koramangala bangalore")
    assert m.get("address") == "80 Feet Road Adugodi Koramangala Bangalore"
    assert m.get("locality") == "80 Feet Road Adugodi Koramangala"
    assert m.get("property_category") == "retail"


def test_a_shorter_repeat_never_shrinks_the_address():
    m = _run("hello", "i have space to rent it out", "retail", "adugodi koramangala bangalore", "koramangala bangalore")
    assert m.get("address") == "Adugodi Koramangala Bangalore"
    assert m.get("locality") == "Adugodi Koramangala"


def test_single_known_place_creates_no_address_fact():
    m = _run("hello", "i have space to rent it out", "retail", "Bangalore", "koramangala")
    assert m.get("locality") == "Koramangala" and not m.has("address")


def test_llm_path_keeps_the_whole_address_even_if_the_model_kept_one_word():
    orch, st, _ = start(turn("Thanks. About how much space is it?", role="owner", fields={
        "property_category": "retail", "transaction_type": "lease", "city": "Bengaluru", "locality": "Koramangala"}))
    orch.handle(st, "adugodi koramangala bangalore")
    m = st.memory
    assert m.get("address") == "Adugodi Koramangala Bangalore"
    assert m.get("locality") == "Adugodi Koramangala"
