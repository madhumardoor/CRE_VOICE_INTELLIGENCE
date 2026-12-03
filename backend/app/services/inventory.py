from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy.orm import Session

from app.database.models import InventoryHistory, PropertyInventory

_TRACKED = ["status", "available_area", "area_unit", "currency", "asking_rent", "rent_basis",
            "rent_period", "asking_price", "security_deposit", "lock_in_months",
            "availability_date", "exclusive_mandate", "verified", "source"]


def _plain(v):
    if hasattr(v, "value"):
        return v.value
    if isinstance(v, Decimal):
        return format(v.normalize(), "f")
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def snapshot(inv: PropertyInventory) -> dict:
    return {f: _plain(getattr(inv, f)) for f in _TRACKED}


def record_history(db: Session, inv: PropertyInventory, change_type: str, before: dict | None) -> None:
    after = snapshot(inv)
    changes = after if before is None else {
        k: {"old": before[k], "new": after[k]} for k in after if before[k] != after[k]}
    if change_type == "updated" and not changes:
        return
    db.add(InventoryHistory(inventory_id=inv.id, changed_at=datetime.now(timezone.utc),
                            change_type=change_type, changes=changes))
