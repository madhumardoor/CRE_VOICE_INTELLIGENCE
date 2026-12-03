import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import Pagination
from app.core import enums as E
from app.database.models import Contact, Requirement
from app.database.session import get_db
from app.schemas.common import Page
from app.schemas.entities import RequirementCreate, RequirementOut, RequirementUpdate
from app.services import crud

router = APIRouter(prefix="/requirements", tags=["requirements"])


@router.post("", response_model=RequirementOut, status_code=201)
def create_requirement(body: RequirementCreate, db: Session = Depends(get_db)):
    crud.require_exists(db, Contact, body.contact_id, "contact_id")
    obj = Requirement(**body.model_dump())
    db.add(obj)
    crud.commit(db)
    return obj


@router.get("", response_model=Page[RequirementOut])
def list_requirements(category: E.PropertyCategory | None = None, city: str | None = None,
                      status: E.RequirementStatus | None = None,
                      contact_id: uuid.UUID | None = None, page: Pagination = Depends(),
                      db: Session = Depends(get_db)):
    f = []
    if category:
        f.append(Requirement.category == category)
    if city:
        f.append(Requirement.city.ilike(city))
    if status:
        f.append(Requirement.status == status)
    if contact_id:
        f.append(Requirement.contact_id == contact_id)
    return crud.list_page(db, Requirement, f, Requirement.created_at.desc(), page.limit, page.offset)


@router.get("/{id}", response_model=RequirementOut)
def get_requirement(id: uuid.UUID, db: Session = Depends(get_db)):
    return crud.get_or_404(db, Requirement, id)


@router.put("/{id}", response_model=RequirementOut)
def update_requirement(id: uuid.UUID, body: RequirementUpdate, db: Session = Depends(get_db)):
    obj = crud.get_or_404(db, Requirement, id)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(obj, k, v)
    crud.commit(db)
    return obj
