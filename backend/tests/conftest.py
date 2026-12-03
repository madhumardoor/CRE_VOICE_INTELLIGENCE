import os

os.environ["API_KEYS"] = "test-key"  # must be set before the app is imported

os.environ["LLM_PROVIDER"] = "mock"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.database.base import Base
from app.database.models import *  # noqa: F401,F403  (register tables)
from app.database.session import get_db
from app.main import app

_url = get_settings().test_database_url
if _url:
    engine = create_engine(_url)
else:
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
TestSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture(scope="session", autouse=True)
def _schema():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture(autouse=True)
def _clean():
    yield
    with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())


@pytest.fixture
def db():
    with TestSession() as s:
        yield s


@pytest.fixture
def client():
    def _db():
        with TestSession() as s:
            yield s
    app.dependency_overrides[get_db] = _db
    with TestClient(app, headers={"X-API-Key": "test-key"}) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def anon_client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def org(client):
    return client.post("/api/v1/organizations", json={"name": "Acme", "org_type": "corporate",
                                                      "city": "Bengaluru"}).json()


@pytest.fixture
def owner(client, org):
    return client.post("/api/v1/contacts", json={
        "full_name": "Test Owner", "contact_type": "property_owner",
        "organization_id": org["id"], "phone": "+910000099001"}).json()


@pytest.fixture
def prop(client, owner):
    return client.post("/api/v1/properties", json={
        "name": "Test Tower", "category": "office", "city": "Bengaluru", "locality": "Whitefield",
        "total_area": "50000", "area_unit": "sqft", "building_grade": "A",
        "owner_contact_id": owner["id"], "attributes": {"floor": "3"}}).json()
