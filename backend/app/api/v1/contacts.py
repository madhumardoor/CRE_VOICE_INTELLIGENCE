import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import Pagination
from app.core import enums as E
from app.database.models import Contact, Organization
from app.database.session import get_db
from app.schemas.common import Page
from app.schemas.entities import ContactCreate, ContactOut, ContactUpdate
from app.services import crud

router = APIRouter(prefix="/contacts", tags=["contacts"])


@router.post("", response_model=ContactOut, status_code=201)
def create_contact(body: ContactCreate, db: Session = Depends(get_db)):
    crud.require_exists(db, Organization, body.organization_id, "organization_id")
    obj = Contact(**body.model_dump())
    db.add(obj)
    crud.commit(db)
    return obj


@router.get("", response_model=Page[ContactOut])
def list_contacts(contact_type: E.ContactType | None = None, city: str | None = None,
                  organization_id: uuid.UUID | None = None,
                  page: Pagination = Depends(), db: Session = Depends(get_db)):
    f = []
    if contact_type:
        f.append(Contact.contact_type == contact_type)
    if city:
        f.append(Contact.city.ilike(city))
    if organization_id:
        f.append(Contact.organization_id == organization_id)
    return crud.list_page(db, Contact, f, Contact.full_name, page.limit, page.offset)


@router.get("/{id}", response_model=ContactOut)
def get_contact(id: uuid.UUID, db: Session = Depends(get_db)):
    return crud.get_or_404(db, Contact, id)


@router.put("/{id}", response_model=ContactOut)
def update_contact(id: uuid.UUID, body: ContactUpdate, db: Session = Depends(get_db)):
    obj = crud.get_or_404(db, Contact, id)
    data = body.model_dump(exclude_unset=True)
    crud.require_exists(db, Organization, data.get("organization_id"), "organization_id")
    for k, v in data.items():
        setattr(obj, k, v)
    crud.commit(db)
    return obj
