import uuid


def req(contact_id, **kw):
    body = {"contact_id": contact_id, "category": "office", "transaction_type": "lease",
            "city": "Bengaluru", "locality": "Whitefield", "area_min": "30000", "area_unit": "sqft",
            "currency": "INR", "budget_max": "100", "budget_basis": "per_area",
            "budget_period": "month", "preferred_language": "kn"}
    body.update(kw)
    return body


def test_create_get_list_update(client, owner):
    r = client.post("/api/v1/requirements", json=req(owner["id"]))
    assert r.status_code == 201
    rid = r.json()["id"]
    assert r.json()["status"] == "open" and r.json()["preferred_language"] == "kn"
    assert client.get(f"/api/v1/requirements/{rid}").json()["area_unit"] == "sqft"
    assert client.get("/api/v1/requirements?category=office&status=open").json()["total"] == 1
    assert client.put(f"/api/v1/requirements/{rid}", json={"status": "closed"}).json()["status"] == "closed"
    assert client.get("/api/v1/requirements?status=open").json()["total"] == 0


def test_lease_budget_needs_period_and_basis(client, owner):
    body = req(owner["id"])
    del body["budget_period"]
    assert client.post("/api/v1/requirements", json=body).status_code == 422


def test_budget_needs_currency_and_area_needs_unit(client, owner):
    b = req(owner["id"])
    del b["currency"]
    assert client.post("/api/v1/requirements", json=b).status_code == 422
    b = req(owner["id"])
    del b["area_unit"]
    assert client.post("/api/v1/requirements", json=b).status_code == 422


def test_min_greater_than_max_rejected(client, owner):
    assert client.post("/api/v1/requirements", json=req(owner["id"], area_max="100")).status_code == 422


def test_unknown_contact(client):
    assert client.post("/api/v1/requirements", json=req(str(uuid.uuid4()))).status_code == 422


def test_purchase_budget_needs_no_period(client, owner):
    body = req(owner["id"], transaction_type="buy", category="industrial", budget_max="500000000")
    del body["budget_period"], body["budget_basis"]
    assert client.post("/api/v1/requirements", json=body).status_code == 201
