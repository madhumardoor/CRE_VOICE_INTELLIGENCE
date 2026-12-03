import uuid

from app.database.models import ContactSuppression


def start(client, **kw):
    r = client.post("/api/v1/conversations/start", json=kw)
    assert r.status_code == 201, r.text
    return r.json()


def say(client, sid, text):
    r = client.post("/api/v1/conversations/message", json={"session_id": sid, "text": text})
    assert r.status_code == 200, r.text
    return r.json()


def test_requires_auth(anon_client):
    assert anon_client.post("/api/v1/conversations/start", json={}).status_code == 401


def test_full_conversation_persisted(client):
    s = start(client, agent_type="requirement")
    assert "AI assistant" in s["opening_message"] and s["status"] == "active"
    sid = s["session_id"]
    say(client, sid, "yes")
    r = say(client, sid, "I need 30000 sq ft office in Whitefield to lease")
    assert r["facts"]["property_category"]["value"] == "office"
    assert r["facts"]["city"]["source"] == "inferred" and "budget" in r["missing_slots"]
    r = say(client, sid, "Who won the cricket match?")
    assert r["domain"] == "off_topic" and r["status"] == "active"
    g = client.get(f"/api/v1/conversations/{sid}").json()
    assert [m["speaker"] for m in g["messages"][:3]] == ["assistant", "customer", "assistant"]
    assert g["messages"][0]["seq"] == 0 and g["structured"]["area"]["value"] == 30000
    assert g["structured"]["property_requirement"]["transaction"] == "lease"


def test_agent_inferred_from_contact_type_and_contact_id(client):
    c = client.post("/api/v1/contacts", json={"full_name": "Brok", "contact_type": "broker",
                                              "phone": "+910000077001"}).json()
    s = start(client, contact_id=c["id"])
    assert s["agent_type"] == "broker"


def test_unknown_session_and_contact(client):
    assert client.post("/api/v1/conversations/message", json={"session_id": str(uuid.uuid4()), "text": "hi"}).status_code == 404
    assert client.post("/api/v1/conversations/message", json={"session_id": "nope", "text": "hi"}).status_code == 422
    assert client.post("/api/v1/conversations/start", json={"contact_id": str(uuid.uuid4())}).status_code == 422
    assert client.post("/api/v1/conversations/message", json={"session_id": str(uuid.uuid4()), "text": ""}).status_code == 422
    assert client.get(f"/api/v1/conversations/{uuid.uuid4()}").status_code == 404


def test_opt_out_writes_suppression_and_blocks_new_calls(client, db):
    c = client.post("/api/v1/contacts", json={"full_name": "Opt", "contact_type": "corporate_tenant",
                                              "phone": "+910000077002"}).json()
    sid = start(client, contact_id=c["id"])["session_id"]
    r = say(client, sid, "Please don't call me again")
    assert r["status"] == "opted_out" and r["ended"]
    assert db.query(ContactSuppression).filter_by(contact_id=uuid.UUID(c["id"])).count() == 1
    assert say(client, sid, "I need an office")["reply"] == "This conversation has ended."
    # new conversation by contact id AND by bare phone number are both refused
    assert client.post("/api/v1/conversations/start", json={"contact_id": c["id"]}).status_code == 403
    assert client.post("/api/v1/conversations/start", json={"phone": "+910000077002"}).status_code == 403
    assert client.post("/api/v1/conversations/start", json={"phone": "+910000077003"}).status_code == 201


def test_escalation_and_urgent_flags_stored(client):
    sid = start(client, agent_type="management")["session_id"]
    say(client, sid, "yes")
    r = say(client, sid, "there is a flood in the basement, urgent")
    assert r["escalation_requested"] is True
    assert client.get(f"/api/v1/conversations/{sid}").json()["structured"]["urgent"] is True
    sid2 = start(client)["session_id"]
    assert say(client, sid2, "let me talk to a human")["status"] == "escalated"


def test_original_text_stored_verbatim(client):
    sid = start(client, agent_type="requirement")["session_id"]
    say(client, sid, "yes")
    say(client, sid, "  I need ₹25 lakhs/month  office space!  ")
    msgs = client.get(f"/api/v1/conversations/{sid}").json()["messages"]
    assert any(m["text"] == "  I need ₹25 lakhs/month  office space!  " for m in msgs)
