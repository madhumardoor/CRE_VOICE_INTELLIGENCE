from sqlalchemy import func, select

from app.core.enums import PropertyCategory
from app.database.models import Contact, Property, PropertyInventory, Requirement
from app.services.seed import seed


def test_seed_is_idempotent_and_covers_all_categories(db):
    seed(db)
    counts = {m: db.scalar(select(func.count()).select_from(m)) for m in (Contact, Property, PropertyInventory, Requirement)}
    seed(db)
    for m, n in counts.items():
        assert db.scalar(select(func.count()).select_from(m)) == n
    cats = set(db.scalars(select(Property.category).distinct()))
    assert cats == set(PropertyCategory)


def test_seed_data_is_flagged_synthetic_and_not_dialable(db):
    seed(db)
    contacts = db.scalars(select(Contact)).all()
    assert contacts and all(c.is_synthetic for c in contacts)
    assert all(c.phone.startswith("+910") and c.email.endswith(".invalid") for c in contacts)
    types = {c.contact_type.value for c in contacts}
    assert {"corporate_tenant", "broker", "property_owner", "property_operator"} <= types


def test_seeded_data_visible_via_api(client, db):
    seed(db)
    assert client.get("/api/v1/contacts?contact_type=broker").json()["total"] == 3
    assert client.get("/api/v1/properties?limit=200").json()["total"] == 12
