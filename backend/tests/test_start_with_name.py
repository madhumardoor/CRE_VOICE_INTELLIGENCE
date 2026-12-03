"""The lead's name given to /conversations/start (or taken from the contact record) is stored with the session."""


def test_start_with_contact_name_stores_it_for_the_greeting_and_prompt(client):
    r = client.post("/api/v1/conversations/start", json={"agent_type": "broker", "contact_name": "Mr. Rahul Shetty"})
    assert r.status_code == 201, r.text
    got = client.get(f"/api/v1/conversations/{r.json()['session_id']}").json()
    assert got["flags"]["callee_name"] == "Mr. Rahul Shetty"


def test_start_without_a_name_has_no_callee_name(client):
    r = client.post("/api/v1/conversations/start", json={"agent_type": "inventory"})
    assert r.status_code == 201
    assert "callee_name" not in client.get(f"/api/v1/conversations/{r.json()['session_id']}").json()["flags"]


def test_start_rejects_an_overlong_name(client):
    assert client.post("/api/v1/conversations/start", json={"contact_name": "x" * 81}).status_code == 422
