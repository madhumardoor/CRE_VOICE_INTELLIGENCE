def lease(prop_id, **kw):
    body = {"property_id": prop_id, "transaction_type": "lease", "available_area": "10000",
            "area_unit": "sqft", "currency": "INR", "asking_rent": "100",
            "rent_basis": "per_area", "rent_period": "month"}
    body.update(kw)
    return body


def test_create_is_unverified_even_if_client_claims_otherwise(client, prop):
    r = client.post("/api/v1/inventory", json=lease(prop["id"], verified=True))
    assert r.status_code == 201
    assert r.json()["verified"] is False and r.json()["verified_at"] is None


def test_rent_requires_period_and_basis(client, prop):
    body = lease(prop["id"])
    del body["rent_period"]
    assert client.post("/api/v1/inventory", json=body).status_code == 422
    body = lease(prop["id"])
    del body["rent_basis"]
    assert client.post("/api/v1/inventory", json=body).status_code == 422


def test_monthly_and_annual_rent_stay_distinct(client, prop):
    m = client.post("/api/v1/inventory", json=lease(prop["id"], rent_period="month")).json()
    y = client.post("/api/v1/inventory", json=lease(prop["id"], rent_period="year")).json()
    assert m["rent_period"] == "month" and y["rent_period"] == "year"
    assert m["asking_rent"] == y["asking_rent"]  # same number, different meaning, preserved


def test_currency_required_with_amount(client, prop):
    body = lease(prop["id"])
    del body["currency"]
    assert client.post("/api/v1/inventory", json=body).status_code == 422


def test_lease_vs_sale_fields(client, prop):
    assert client.post("/api/v1/inventory", json=lease(prop["id"], asking_price="1000000")).status_code == 422
    sale = {"property_id": prop["id"], "transaction_type": "sell", "currency": "INR",
            "asking_price": "500000000"}
    assert client.post("/api/v1/inventory", json=sale).status_code == 201
    assert client.post("/api/v1/inventory", json={**sale, "asking_rent": "5", "rent_basis": "total",
                                                  "rent_period": "month"}).status_code == 422


def test_unit_must_belong_to_property(client, prop):
    other = client.post("/api/v1/properties", json={"name": "O", "category": "office", "city": "B"}).json()
    unit = client.post(f"/api/v1/properties/{other['id']}/units", json={"unit_label": "1"}).json()
    assert client.post("/api/v1/inventory", json=lease(prop["id"], unit_id=unit["id"])).status_code == 422


def test_verify_then_edit_resets_verification(client, prop):
    inv = client.post("/api/v1/inventory", json=lease(prop["id"])).json()
    v = client.post(f"/api/v1/inventory/{inv['id']}/verify", json={"source": "owner call"}).json()
    assert v["verified"] is True and v["verified_at"] is not None
    u = client.put(f"/api/v1/inventory/{inv['id']}", json={"status": "partially_leased"}).json()
    assert u["status"] == "partially_leased" and u["verified"] is False and u["verified_at"] is None


def test_history_is_preserved(client, prop):
    inv = client.post("/api/v1/inventory", json=lease(prop["id"])).json()
    client.put(f"/api/v1/inventory/{inv['id']}", json={"available_area": "6000"})
    client.put(f"/api/v1/inventory/{inv['id']}", json={"available_area": "6000"})  # no-op: not logged
    hist = client.get(f"/api/v1/inventory/{inv['id']}/history").json()
    assert [h["change_type"] for h in hist] == ["created", "updated"]
    assert hist[1]["changes"]["available_area"] == {"old": "10000", "new": "6000"}


def test_update_cannot_break_invariants(client, prop):
    inv = client.post("/api/v1/inventory", json=lease(prop["id"])).json()
    assert client.put(f"/api/v1/inventory/{inv['id']}", json={"asking_price": "5"}).status_code == 422


def test_inventory_filters(client, prop):
    client.post("/api/v1/inventory", json=lease(prop["id"]))
    assert client.get("/api/v1/inventory?category=office&city=Bengaluru&verified=false").json()["total"] == 1
    assert client.get("/api/v1/inventory?category=hotel").json()["total"] == 0
    assert client.get("/api/v1/inventory?verified=true").json()["total"] == 0
