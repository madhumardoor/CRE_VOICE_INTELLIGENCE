"""Database verification. Run from backend/:  python -m scripts.verify_db
Checks connectivity, applied migration, expected tables, row counts and that
every property category is represented in the synthetic data."""
import sys

from sqlalchemy import func, inspect, select, text

from app.core.enums import PropertyCategory
from app.database.models import (Contact, Organization, Property, PropertyInventory,
                                 Requirement)
from app.database.session import engine, SessionLocal

EXPECTED = {"organizations", "contacts", "properties", "property_units", "property_inventory",
            "inventory_history", "requirements"}


def main() -> int:
    ok = True
    with engine.connect() as c:
        print("PostgreSQL:", c.execute(text("select version()")).scalar().split(",")[0])
        print("Alembic revision:", c.execute(text("select version_num from alembic_version")).scalar())
    missing = EXPECTED - set(inspect(engine).get_table_names())
    print("Tables:", "all present" if not missing else f"MISSING {missing}")
    ok &= not missing
    with SessionLocal() as db:
        for m in (Organization, Contact, Property, PropertyInventory, Requirement):
            print(f"  {m.__tablename__:20s} {db.scalar(select(func.count()).select_from(m))}")
        have = {r[0] for r in db.execute(select(Property.category).distinct())}
        gap = {c.value for c in PropertyCategory} - {h.value for h in have}
        print("Property categories covered:", "all 10" if not gap else f"missing {sorted(gap)}")
        ok &= not gap
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
