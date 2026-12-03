import uuid


def test_org_crud(client):
    r = client.post("/api/v1/organizations", json={"name": "Acme", "org_type": "brokerage"})
    assert r.status_code == 201
    oid = r.json()["id"]
    assert client.get(f"/api/v1/organizations/{oid}").json()["name"] == "Acme"
    r = client.put(f"/api/v1/organizations/{oid}", json={"city": "Mumbai"})
    assert r.json()["city"] == "Mumbai" and r.json()["name"] == "Acme"
    assert client.get("/api/v1/organizations?org_type=brokerage").json()["total"] == 1
    assert client.get("/api/v1/organizations?org_type=corporate").json()["total"] == 0


def test_org_invalid_type(client):
    assert client.post("/api/v1/organizations", json={"name": "X", "org_type": "bogus"}).status_code == 422


def test_contact_crud_and_filters(client, org):
    r = client.post("/api/v1/contacts", json={
        "full_name": "Ravi", "contact_type": "broker", "organization_id": org["id"],
        "phone": "+910000099002", "preferred_language": "kn", "city": "Bengaluru"})
    assert r.status_code == 201
    cid = r.json()["id"]
    assert client.get(f"/api/v1/contacts/{cid}").json()["preferred_language"] == "kn"
    assert client.put(f"/api/v1/contacts/{cid}", json={"designation": "Partner"}).json()["designation"] == "Partner"
    assert client.get("/api/v1/contacts?contact_type=broker").json()["total"] == 1
    assert client.get("/api/v1/contacts?contact_type=investor").json()["total"] == 0


def test_contact_rejects_bad_phone_and_language(client):
    base = {"full_name": "A", "contact_type": "broker"}
    assert client.post("/api/v1/contacts", json={**base, "phone": "98450 12345"}).status_code == 422
    assert client.post("/api/v1/contacts", json={**base, "preferred_language": "fr"}).status_code == 422


def test_duplicate_phone_conflict(client):
    body = {"full_name": "A", "contact_type": "broker", "phone": "+910000099003"}
    assert client.post("/api/v1/contacts", json=body).status_code == 201
    assert client.post("/api/v1/contacts", json={**body, "full_name": "B"}).status_code == 409


def test_contact_unknown_org(client):
    r = client.post("/api/v1/contacts", json={"full_name": "A", "contact_type": "broker",
                                              "organization_id": str(uuid.uuid4())})
    assert r.status_code == 422


def test_not_found_and_pagination(client):
    assert client.get(f"/api/v1/contacts/{uuid.uuid4()}").status_code == 404
    for i in range(5):
        client.post("/api/v1/contacts", json={"full_name": f"C{i}", "contact_type": "investor"})
    page = client.get("/api/v1/contacts?limit=2&offset=2").json()
    assert page["total"] == 5 and len(page["items"]) == 2 and page["offset"] == 2
    assert client.get("/api/v1/contacts?limit=0").status_code == 422
