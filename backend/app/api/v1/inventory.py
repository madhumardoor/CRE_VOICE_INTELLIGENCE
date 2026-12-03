import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import Pagination
from app.core import enums as E
from app.database.models import InventoryHistory, Property, PropertyInventory, PropertyUnit
from app.database.session import get_db
from app.schemas.common import Page
from app.schemas.entities import (InventoryBase, InventoryCreate, InventoryHistoryOut,
                                  InventoryOut, InventoryUpdate, InventoryVerify)
from app.services import crud
from app.services.inventory import record_history, snapshot

router = APIRouter(prefix="/inventory", tags=["inventory"])


@router.post("", response_model=InventoryOut, status_code=201)
def create_inventory(body: InventoryCreate, db: Session = Depends(get_db)):
    crud.require_exists(db, Property, body.property_id, "property_id")
    if body.unit_id:
        unit = db.get(PropertyUnit, body.unit_id)
        if unit is None or unit.property_id != body.property_id:
            raise HTTPException(422, "unit_id does not belong to this property")
    obj = PropertyInventory(**body.model_dump(), verified=False)  # never verified on creation
    db.add(obj)
    db.flush()
    record_history(db, obj, "created", None)
    crud.commit(db)
    return obj


@router.get("", response_model=Page[InventoryOut])
def list_inventory(status: E.InventoryStatus | None = None,
                   transaction_type: E.TransactionType | None = None,
                   verified: bool | None = None, property_id: uuid.UUID | None = None,
                   category: E.PropertyCategory | None = None, city: str | None = None,
                   page: Pagination = Depends(), db: Session = Depends(get_db)):
    f = []
    if status:
        f.append(PropertyInventory.status == status)
    if transaction_type:
        f.append(PropertyInventory.transaction_type == transaction_type)
    if verified is not None:
        f.append(PropertyInventory.verified == verified)
    if property_id:
        f.append(PropertyInventory.property_id == property_id)
    if category or city:
        sub = select(Property.id)
        if category:
            sub = sub.where(Property.category == category)
        if city:
            sub = sub.where(Property.city.ilike(city))
        f.append(PropertyInventory.property_id.in_(sub))
    return crud.list_page(db, PropertyInventory, f, PropertyInventory.created_at.desc(),
                          page.limit, page.offset)


@router.get("/{id}", response_model=InventoryOut)
def get_inventory(id: uuid.UUID, db: Session = Depends(get_db)):
    return crud.get_or_404(db, PropertyInventory, id)


@router.put("/{id}", response_model=InventoryOut)
def update_inventory(id: uuid.UUID, body: InventoryUpdate, db: Session = Depends(get_db)):
    obj = crud.get_or_404(db, PropertyInventory, id)
    changes = body.model_dump(exclude_unset=True)
    current = {c: getattr(obj, c) for c in InventoryBase.model_fields}
    try:
        InventoryBase(**{**current, **changes})
    except ValidationError as exc:
        raise crud.validation_error(exc) from exc
    before = snapshot(obj)
    for k, v in changes.items():
        setattr(obj, k, v)
    # Any commercial edit invalidates earlier verification until re-confirmed.
    if changes and obj.verified:
        obj.verified, obj.verified_at = False, None
    db.flush()
    record_history(db, obj, "updated", before)
    crud.commit(db)
    return obj


@router.post("/{id}/verify", response_model=InventoryOut)
def verify_inventory(id: uuid.UUID, body: InventoryVerify, db: Session = Depends(get_db)):
    obj = crud.get_or_404(db, PropertyInventory, id)
    before = snapshot(obj)
    obj.verified = body.verified
    obj.verified_at = datetime.now(timezone.utc) if body.verified else None
    obj.source = body.source
    db.flush()
    record_history(db, obj, "updated", before)
    crud.commit(db)
    return obj


@router.get("/{id}/history", response_model=list[InventoryHistoryOut])
def inventory_history(id: uuid.UUID, db: Session = Depends(get_db)):
    crud.get_or_404(db, PropertyInventory, id)
    return db.scalars(select(InventoryHistory).where(InventoryHistory.inventory_id == id)
                      .order_by(InventoryHistory.changed_at)).all()
