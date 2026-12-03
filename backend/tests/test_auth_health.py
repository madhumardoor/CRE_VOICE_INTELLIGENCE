def test_health_is_public(anon_client):
    r = anon_client.get("/health")
    assert r.status_code == 200


def test_api_requires_key(anon_client):
    assert anon_client.get("/api/v1/contacts").status_code == 401


def test_api_rejects_wrong_key(anon_client):
    assert anon_client.get("/api/v1/contacts", headers={"X-API-Key": "nope"}).status_code == 401
