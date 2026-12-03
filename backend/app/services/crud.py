import uuid
import json
from typing import TypeVar

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

T = TypeVar("T")


def get_or_404(db: Session, model: type[T], id_: uuid.UUID) -> T:
    obj = db.get(model, id_)
    if obj is None:
        raise HTTPException(404, f"{model.__name__} {id_} not found")
    return obj


def require_exists(db: Session, model, id_: uuid.UUID | None, label: str) -> None:
    if id_ is not None and db.get(model, id_) is None:
        raise HTTPException(422, f"{label} {id_} does not exist")


def list_page(db: Session, model, filters: list, order_col, limit: int, offset: int) -> dict:
    stmt = select(model)
    count = select(func.count()).select_from(model)
    for f in filters:
        stmt, count = stmt.where(f), count.where(f)
    items = db.scalars(stmt.order_by(order_col).limit(limit).offset(offset)).all()
    return {"items": items, "total": db.scalar(count), "limit": limit, "offset": offset}


def commit(db: Session) -> None:
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, f"Integrity error: {exc.orig}") from exc


def validation_error(exc) -> HTTPException:
    """422 with a JSON-safe error list (pydantic's raw errors may hold Decimals/enums)."""
    return HTTPException(422, json.loads(exc.json(include_url=False, include_context=False,
                                                  include_input=False)))
