import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.deps import Pagination
from app.core import enums as E
from app.database.models import Contact, Organization, Property, PropertyUnit
from app.database.session import get_db
from app.schemas.common import Page
from app.schemas.entities import (PropertyBase, PropertyCreate, PropertyOut, PropertyUpdate,
                                  UnitCreate, UnitOut)
from app.services import crud

router = APIRouter(prefix="/properties", tags=["properties"])


def _check_refs(db, data):
    crud.require_exists(db, Contact, data.get("owner_contact_id"), "owner_contact_id")
    crud.require_exists(db, Organization, data.get("owner_organization_id"), "owner_organization_id")


@router.post("", response_model=PropertyOut, status_code=201)
def create_property(body: PropertyCreate, db: Session = Depends(get_db)):
    data = body.model_dump()
    _check_refs(db, data)
    obj = Property(**data)
    db.add(obj)
    crud.commit(db)
    return obj


@router.get("", response_model=Page[PropertyOut])
def list_properties(category: E.PropertyCategory | None = None, city: str | None = None,
                    locality: str | None = None, page: Pagination = Depends(),
                    db: Session = Depends(get_db)):
    f = []
    if category:
        f.append(Property.category == category)
    if city:
        f.append(Property.city.ilike(city))
    if locality:
        f.append(Property.locality.ilike(locality))
    return crud.list_page(db, Property, f, Property.name, page.limit, page.offset)


@router.get("/{id}", response_model=PropertyOut)
def get_property(id: uuid.UUID, db: Session = Depends(get_db)):
    return crud.get_or_404(db, Property, id)


@router.put("/{id}", response_model=PropertyOut)
def update_property(id: uuid.UUID, body: PropertyUpdate, db: Session = Depends(get_db)):
    obj = crud.get_or_404(db, Property, id)
    changes = body.model_dump(exclude_unset=True)
    _check_refs(db, changes)
    current = {c: getattr(obj, c) for c in PropertyBase.model_fields}
    try:  # re-validate the merged record so category/attribute rules still hold
        PropertyBase(**{**current, **changes})
    except ValidationError as exc:
        raise crud.validation_error(exc) from exc
    for k, v in changes.items():
        setattr(obj, k, v)
    crud.commit(db)
    return obj


@router.post("/{id}/units", response_model=UnitOut, status_code=201)
def add_unit(id: uuid.UUID, body: UnitCreate, db: Session = Depends(get_db)):
    crud.get_or_404(db, Property, id)
    obj = PropertyUnit(property_id=id, **body.model_dump())
    db.add(obj)
    crud.commit(db)
    return obj


@router.get("/{id}/units", response_model=list[UnitOut])
def list_units(id: uuid.UUID, db: Session = Depends(get_db)):
    return crud.get_or_404(db, Property, id).units
