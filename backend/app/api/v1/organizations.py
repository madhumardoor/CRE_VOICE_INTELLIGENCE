import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import Pagination
from app.core import enums as E
from app.database.models import Organization
from app.database.session import get_db
from app.schemas.common import Page
from app.schemas.entities import OrganizationCreate, OrganizationOut, OrganizationUpdate
from app.services import crud

router = APIRouter(prefix="/organizations", tags=["organizations"])


@router.post("", response_model=OrganizationOut, status_code=201)
def create_org(body: OrganizationCreate, db: Session = Depends(get_db)):
    obj = Organization(**body.model_dump())
    db.add(obj)
    crud.commit(db)
    return obj


@router.get("", response_model=Page[OrganizationOut])
def list_orgs(org_type: E.OrganizationType | None = None, city: str | None = None,
              page: Pagination = Depends(), db: Session = Depends(get_db)):
    f = []
    if org_type:
        f.append(Organization.org_type == org_type)
    if city:
        f.append(Organization.city.ilike(city))
    return crud.list_page(db, Organization, f, Organization.name, page.limit, page.offset)


@router.get("/{id}", response_model=OrganizationOut)
def get_org(id: uuid.UUID, db: Session = Depends(get_db)):
    return crud.get_or_404(db, Organization, id)


@router.put("/{id}", response_model=OrganizationOut)
def update_org(id: uuid.UUID, body: OrganizationUpdate, db: Session = Depends(get_db)):
    obj = crud.get_or_404(db, Organization, id)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(obj, k, v)
    crud.commit(db)
    return obj
