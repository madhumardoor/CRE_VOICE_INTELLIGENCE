import pytest

CATS = ["office", "warehouse", "industrial", "retail", "shopping_complex", "coworking",
        "commercial_land", "hotel", "hospitality", "other"]


@pytest.mark.parametrize("cat", CATS)
def test_every_category_accepted(client, cat):
    r = client.post("/api/v1/properties", json={"name": f"P-{cat}", "category": cat, "city": "Bengaluru"})
    assert r.status_code == 201 and r.json()["category"] == cat


def test_category_specific_attributes(client):
    ok = client.post("/api/v1/properties", json={
        "name": "W", "category": "warehouse", "city": "Hoskote",
        "attributes": {"clear_height_m": 12, "loading_docks": 10}})
    assert ok.status_code == 201
    bad = client.post("/api/v1/properties", json={
        "name": "W2", "category": "warehouse", "city": "Hoskote", "attributes": {"star_classification": 5}})
    assert bad.status_code == 422


def test_area_needs_unit(client):
    r = client.post("/api/v1/properties", json={"name": "X", "category": "office", "city": "B", "total_area": "100"})
    assert r.status_code == 422


def test_update_revalidates_attributes(client, prop):
    r = client.put(f"/api/v1/properties/{prop['id']}", json={"category": "hotel"})
    assert r.status_code == 422  # 'floor' is not a hotel attribute
    r = client.put(f"/api/v1/properties/{prop['id']}", json={"locality": "Indiranagar"})
    assert r.status_code == 200 and r.json()["locality"] == "Indiranagar"


def test_filters(client, prop):
    assert client.get("/api/v1/properties?category=office&city=bengaluru").json()["total"] == 1
    assert client.get("/api/v1/properties?category=hotel").json()["total"] == 0


def test_units(client, prop):
    r = client.post(f"/api/v1/properties/{prop['id']}/units",
                    json={"unit_label": "3A", "floor": "3", "area": "10000", "area_unit": "sqft"})
    assert r.status_code == 201
    assert client.post(f"/api/v1/properties/{prop['id']}/units", json={"unit_label": "3A"}).status_code == 409
    assert len(client.get(f"/api/v1/properties/{prop['id']}/units").json()) == 1


def test_unknown_owner(client):
    import uuid
    r = client.post("/api/v1/properties", json={"name": "X", "category": "office", "city": "B",
                                                "owner_contact_id": str(uuid.uuid4())})
    assert r.status_code == 422
