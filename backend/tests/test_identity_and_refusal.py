"""From a real voice-test: "sorry from where" was taken as a yes, and "no" to the role question looped."""
import pytest

from app.agents.orchestrator import Orchestrator, SessionState


def _call(*texts):
    o, st = Orchestrator(), SessionState()
    o.opening_message(st)
    return st, [o.handle(st, t) for t in texts]


@pytest.mark.parametrize("q", ["sorry from where", "which company is this", "where are you calling from", "what company"])
def test_where_are_you_calling_from_is_answered_not_taken_as_yes(q):
    st, out = _call(q)
    assert "Login Realty" in out[0].reply and "expansion or new commercial space" not in out[0].reply


def test_no_to_the_role_question_is_not_repeated_and_ends_politely_on_the_second_no():
    st, out = _call("yes", "no", "i said no")
    assert "expansion or new commercial space, or do you have space" not in out[1].reply
    assert out[1].reply != out[0].reply
    assert st.status == "closed_politely" and "Goodbye" in out[2].reply


def test_a_real_answer_after_the_first_no_still_continues():
    st, out = _call("yes", "no", "actually i have an office to lease")
    assert st.status == "active" and st.memory.get("property_category") == "office"


def test_a_sentence_that_starts_with_no_but_gives_details_is_not_a_refusal():
    st, out = _call("yes", "no im operator in indicube i have inventory details")
    assert st.status == "active" and "Goodbye" not in out[1].reply
    assert st.agent_type == "inventory"


def test_coworking_operator_counts_as_having_space_to_offer():
    st, out = _call("yes", "im coworking operator")
    assert st.agent_type == "inventory" and "lease or for sale" in out[1].reply
